import copy
import math
import os
from functools import partial
import numpy as np
import wandb
import torch
torch.multiprocessing.set_sharing_strategy('file_system')

from torch_geometric.nn import DataParallel

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64000, rlimit[1]))

import yaml

from utils.diffusion_utils import t_to_sigma as t_to_sigma_compl
from datasets.pdbbind_md import construct_loader
from utils.parsing_md import parse_train_args
from utils.training import train_epoch, test_epoch, loss_function, finetune_epoch, inference_epoch, finetune_test_epoch
from utils.utils import save_yaml_file, get_optimizer_and_scheduler, get_model, ExponentialMovingAverage, format_losses
import time
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"

gpus = list(range(torch.cuda.device_count()))
print('Available GPU count:',len(gpus))
def train(args, model, optimizer, scheduler, ema_weights, train_loader, val_loader, t_to_sigma, run_dir, start_epoch):
    best_val_loss = math.inf
    best_val_inference_value = math.inf if args.inference_earlystop_goal == 'min' else 0
    best_epoch = 0
    best_val_inference_epoch = 0
    loss_fn = partial(loss_function, lddt_weight=args.lddt_weight, affinity_weight=args.affinity_weight, tr_weight=args.tr_weight, rot_weight=args.rot_weight,
                      tor_weight=args.tor_weight, res_tr_weight=args.res_tr_weight, res_rot_weight=args.res_rot_weight, res_chi_weight=args.res_chi_weight,
                      no_torsion=args.no_torsion, no_parallel=args.no_parallel, args=args)

    print("Starting training...")
    best_model_name = 'best_model.pt'
    last_model_name = 'last_model.pt'
    koff_model,koff_optimizer,koff_scheduler =None,None,None
    if args.finetune and args.no_parallel:
        best_model_name = 'best_finetune_model.pt'
        last_model_name = 'last_finetune_model.pt'
        from models.layers import KoffHeader
        if args.restart_lr is not None and args.restart_lr ==0.0:
            n_layers = 2
        else:
            n_layers = 1
        koff_model = KoffHeader(input_dim=args.ns-3, hidden_dim=args.ns, dropout=args.dropout,n_layers=n_layers, final_activate="ELU")
        if args.koff_test_model is not None:
            koff_model.load_state_dict(torch.load(os.path.join(args.restart_dir, "koff_"+args.koff_test_model), map_location=torch.device('cpu')))
        koff_optimizer,koff_scheduler = get_optimizer_and_scheduler(args, koff_model)
        koff_model.to(device)

    for epoch in range(args.n_epochs):
        if epoch < start_epoch:
            continue
        if epoch % 5 == 0: print("Run name: ", args.run_name)
        logs = {}
        if not args.only_test:
            start_t = time.time()
            if not args.finetune:
                train_losses = train_epoch(args, model, train_loader, optimizer, device, t_to_sigma, loss_fn, ema_weights)

                main_fmt, main_values = format_losses(losses_dict=train_losses,exclude='base')
                print(f"Epoch {epoch}: Training " + main_fmt.format(*main_values))
                print("training eslape", (time.time()-start_t), end=" | ")
            start_t = time.time()
            if args.finetune and args.finetune_freq != None and (epoch + 1) % args.finetune_freq == 0:
                finetune_loader=train_loader
                finetune_losses = finetune_epoch(model, finetune_loader, device, t_to_sigma, args, optimizer, loss_fn, ema_weights,koff_model=koff_model, koff_optimizer=koff_optimizer)
                
                train_losses=finetune_losses
                main_fmt, main_values = format_losses(losses_dict=finetune_losses)
                print(f"Epoch {epoch}:  Finetune lddt  " + main_fmt.format(*main_values))
            
            if args.use_ema: 
                ema_weights.store(model.parameters())
                ema_weights.copy_to(model.parameters()) # load ema parameters into model for running validation and inference
            print("store model eslape", (time.time()-start_t), end=" | ")
            start_t = time.time()
            if (epoch + 1) % args.val_test_freq == 0:
                if not args.finetune:
                    val_losses = test_epoch(args, model, val_loader, device, t_to_sigma, loss_fn, args.test_sigma_intervals)
                else:
                    val_losses = finetune_test_epoch(args, model, val_loader, device, t_to_sigma, loss_fn, args.test_sigma_intervals,koff_model=koff_model)
                main_fmt, main_values = format_losses(losses_dict=val_losses,exclude='base')
                print(f"Epoch {epoch}:  validation  " + main_fmt.format(*main_values))
                base_fmt, base_values = format_losses(losses_dict=val_losses,prefix='base')
                print(f"Epoch {epoch}: validation base " + base_fmt.format(*base_values))
                if args.finetune_freq is not None and args.finetune_freq >2:
                    import csv
                    with open(os.path.join("./", 'koff_finetune.csv'), 'a') as f:
                        writer = csv.writer(f)
                        writer.writerow([args.restart_dir, args.koff_test_model, args.koff_val_csv, main_fmt.format(*main_values)])
                    exit()

            if args.val_inference_freq != None and (epoch + 1) % args.val_inference_freq == 0:
                inf_metrics = inference_epoch(model, val_loader.dataset.complex_graphs[:args.num_inference_complexes], device, t_to_sigma, args)
                print("Epoch {}: Val inference lddt_rmse {:.3f} lddt_base_rmse {:.3f} lddt_pearson {:.3f} lddt_spearman {:.3f} affinity_rmse {:.3f} affinity_base_rmse {:.3f} affinity_pearson {:.3f} affinity_spearman {:.3f}"
                      .format(epoch, inf_metrics['lddt_rmse'], inf_metrics['lddt_base_rmse'], inf_metrics['lddt_pearson'], inf_metrics['lddt_spearman'], inf_metrics['affinity_rmse'], inf_metrics['affinity_base_rmse'], inf_metrics['affinity_pearson'], inf_metrics['affinity_spearman']))
                print("Epoch {}: Val inference rmsds_lt2 {:.3f} rmsds_lt5 {:.3f}"
                      .format(epoch, inf_metrics['rmsds_lt2'], inf_metrics['rmsds_lt5']))

                logs.update({'valinf_' + k: v for k, v in inf_metrics.items()}, step=epoch + 1)
        else:
            inf_metrics = inference_epoch(model, val_loader.dataset.complex_graphs[:args.num_inference_complexes], device, t_to_sigma, args)
            print("Epoch {}: Val inference lddt_rmse {:.3f} lddt_base_rmse {:.3f} lddt_pearson {:.3f} lddt_spearman {:.3f} affinity_rmse {:.3f} affinity_base_rmse {:.3f} affinity_pearson {:.3f} affinity_spearman {:.3f}"
                  .format(epoch, inf_metrics['lddt_rmse'], inf_metrics['lddt_base_rmse'], inf_metrics['lddt_pearson'], inf_metrics['lddt_spearman'], inf_metrics['affinity_rmse'], inf_metrics['affinity_base_rmse'], inf_metrics['affinity_pearson'], inf_metrics['affinity_spearman']))
            print("Epoch {}: Val inference rmsds_lt2 {:.3f} rmsds_lt5 {:.3f}"
                  .format(epoch, inf_metrics['rmsds_lt2'], inf_metrics['rmsds_lt5']))
            assert 1==0, 'only inference test'
        
        print("validation eslape", (time.time()-start_t), end=" | ")
        start_t = time.time()
        if args.use_ema: 
            ema_weights.copy_to(model.parameters())
            ema_state_dict = copy.deepcopy(model.module.state_dict() if (device.type == 'cuda' and not args.no_parallel) else model.state_dict())
            ema_weights.restore(model.parameters())

        if args.wandb:
            logs.update({'train_' + k: v for k, v in train_losses.items()})
            if (epoch + 1) % args.val_test_freq == 0: logs.update({'val_' + k: v for k, v in val_losses.items()})
            logs['current_lr'] = optimizer.param_groups[0]['lr']
            wandb.log(logs, step=epoch + 1)
        print("wandb eslape", (time.time()-start_t), end=" | ")
        start_t = time.time()
        state_dict = model.module.state_dict() if (device.type == 'cuda' and not args.no_parallel)  else model.state_dict()

        if args.use_ema and args.val_inference_freq != None and (epoch + 1) % args.val_inference_freq == 0:
            torch.save(ema_state_dict, os.path.join(run_dir, f'ema_inference_epoch{epoch}_model.pt'))
        if args.inference_earlystop_metric in logs.keys() and \
                (args.inference_earlystop_goal == 'min' and logs[args.inference_earlystop_metric] <= best_val_inference_value or
                 args.inference_earlystop_goal == 'max' and logs[args.inference_earlystop_metric] >= best_val_inference_value):
            best_val_inference_value = logs[args.inference_earlystop_metric]
            best_val_inference_epoch = epoch
            torch.save(state_dict, os.path.join(run_dir, 'best_inference_epoch_model.pt'))
            if args.use_ema:
                torch.save(ema_state_dict, os.path.join(run_dir, 'best_ema_inference_epoch_model.pt'))
        if not args.finetune:
            val_losses = train_losses
        if (epoch + 1) % args.val_test_freq == 0 and val_losses['loss'] <= best_val_loss:
            best_val_loss = val_losses['loss']
            best_epoch = epoch
            torch.save(state_dict, os.path.join(run_dir, best_model_name))
            if koff_model is not None:
                torch.save(koff_model.state_dict(), os.path.join(run_dir, "koff_"+best_model_name))
            if args.use_ema: torch.save(ema_state_dict, os.path.join(run_dir, 'best_ema_model.pt'))
        if (epoch + 1) % args.val_test_freq == 0:
            print("best epoch",best_epoch)
            torch.save(koff_model.state_dict(), os.path.join(run_dir, f'koff_model_{epoch+1}.pt'))
            torch.save(state_dict, os.path.join(run_dir, f'model_{epoch+1}.pt'))
        print("best model save eslape", (time.time()-start_t))
        start_t = time.time()
        if scheduler:

            if (epoch + 1) % args.val_test_freq == 0:
                scheduler.step(val_losses['loss'])
                if koff_scheduler is not None: koff_scheduler.step(val_losses['loss'])
        
        torch.save({
            'epoch': epoch,
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'ema_weights': ema_weights.state_dict() if args.use_ema else None,
        }, os.path.join(run_dir, last_model_name))

        print("last model save eslape", (time.time()-start_t))
    print("Best Validation Loss {} on Epoch {}".format(best_val_loss, best_epoch))
    print("Best inference metric {} on Epoch {}".format(best_val_inference_value, best_val_inference_epoch))


def main_function(args):
    if args.config:
        config_dict = yaml.load(args.config, Loader=yaml.FullLoader)
        arg_dict = args.__dict__
        for key, value in config_dict.items():
            if isinstance(value, list):
                for v in value:
                    arg_dict[key].append(v)
            else:
                arg_dict[key] = value
        args.config = args.config.name
    assert (args.inference_earlystop_goal == 'max' or args.inference_earlystop_goal == 'min')

    if args.val_inference_freq ==-1:
        args.val_inference_freq =None
    if args.val_inference_freq is not None and args.scheduler is not None:
        assert (args.scheduler_patience > args.val_inference_freq) # otherwise we will just stop training after args.scheduler_patience epochs
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    # construct loader
    t_to_sigma = partial(t_to_sigma_compl, args=args)

    # args.no_parallel=True
    train_loader, val_loader = construct_loader(args, t_to_sigma,no_parallel=args.no_parallel)

    model = get_model(args, device, t_to_sigma=t_to_sigma, no_parallel=args.no_parallel)

    if len(gpus) > 1 and not args.no_parallel:
        model = DataParallel(model, device_ids=gpus).to(device) #output_device=gpus[0]
    # print(model)
    optimizer, scheduler = get_optimizer_and_scheduler(args, model, scheduler_mode=args.inference_earlystop_goal if args.val_inference_freq is not None else 'min')
    # TODO: remove ema_weights
    ema_weights = ExponentialMovingAverage(model.parameters(),decay=args.ema_rate)
    start_epoch = 0
    if args.restart_dir:
        try:
            dict = torch.load(f'{args.restart_dir}/last_model.pt', map_location=torch.device('cpu'))
            if args.restart_lr is not None: dict['optimizer']['param_groups'][0]['lr'] = args.restart_lr
            optimizer.load_state_dict(dict['optimizer'])
            try:
                model.module.load_state_dict(dict['model'], strict=True)
            except:
                model.load_state_dict(dict['model'], strict=True)
            if hasattr(args, 'ema_rate') and args.use_ema:
                ema_weights.load_state_dict(dict['ema_weights'], device=device)
            print("Restarting from epoch", dict['epoch'])
            start_epoch = dict['epoch'] + 1
        except Exception as e:
            print("Exception", e)
            # best_model_name = "best_finetune_model.pt" if args.finetune else "best_model.pt"
            best_model_name = args.koff_test_model if args.finetune else "best_model.pt"
            dict = torch.load(f'{args.restart_dir}/{best_model_name}', map_location=torch.device('cpu'))
            model.load_state_dict(dict, strict=True)
            print("Due to exception had to take the best epoch and no optimiser")

    numel = sum([p.numel() for p in model.parameters()])
    if args.restart_lr is not None and args.restart_lr ==0:
        for param in model.parameters():
            param.requires_grad = False
    print('Model with', numel, 'parameters')

    if args.wandb:
        wandb.init(
            entity='cadd_flow',
            settings=wandb.Settings(start_method="fork"),
            project=args.project,
            name=args.run_name,
            config=args,
            dir=args.log_dir
            # reinit=True
        )
        wandb.log({'numel': numel})

    # record parameters
    run_dir = os.path.join(args.log_dir, args.run_name)
    if not args.only_test:
        os.system(f'cp -r datasets {run_dir}')
        os.system(f'cp -r models {run_dir}')
        os.system(f'cp -r utils {run_dir}')
        os.system(f'cp *.py {run_dir}')
        os.system(f'cp *.sh {run_dir}')
        yaml_file_name = os.path.join(run_dir, 'model_parameters.yml')
        save_yaml_file(yaml_file_name, args.__dict__)
    args.device = device

    train(args, model, optimizer, scheduler, ema_weights, train_loader, val_loader, t_to_sigma, run_dir, start_epoch)


if __name__ == '__main__':
    args = parse_train_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    device = torch.device("cuda:0") if not args.no_parallel else device
    main_function(args=args)
