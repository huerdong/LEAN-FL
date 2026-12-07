import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

import loralib as lora

import threading
import copy
import json
import wandb
import calflops
import pickle

from data_utils.utils import evaluate, get_size_transfer_model
import threading
from settings import GPU, fl_parameters, settings, train_log, device, cpu_device, avail_gpu, LOGGER
from itertools import cycle

DTYPE=torch.float32

COS_FLAG = fl_parameters["enable_cosine"]

LOG_FREQ = 40
BATCH_LOG_FREQ = 25
USE_PROX = fl_parameters["use_prox"]
mu_prox = fl_parameters["prox"]
if USE_PROX:
    print("Using prox")
else:
    print("Not using prox")

wandb.define_metric("loc/step")
wandb.define_metric("loc/*", step_metric="loc/step")

with open(train_log, "w") as log_file:
    log_file.write(json.dumps(settings) + "\n")
    log_file.write(json.dumps(fl_parameters) + "\n")

class TaskSchedulerPlanner:
    # TODO Use pytorch .distributed package
    def __init__(self, client_cnt, fl_instance, plan, staleness=False, simaware=None, simfavor=True):
        self.client_cnt = client_cnt
        self.fl_instance = fl_instance
        self.plan = plan
        self.staleness_aware = False

        self.fl_instance.param_library._toggle_cosine(COS_FLAG)
        
        if staleness:
            self.staleness_aware = True

        self.simaware = False
        self.simfavor = simfavor
        if simaware is not None:
            self.simaware = True
            self.client_distr = simaware

        self.gpu_available_cond = threading.Condition()
        #self.gpu_available_sema = threading.BoundedSemaphore(4)

        self.avail_gpu = avail_gpu
        avail_gpu_count = len(self.avail_gpu)
        if self.client_cnt < avail_gpu_count:
            avail_gpu_count = self.client_cnt
        avail_gpu_list = list(self.avail_gpu)[:avail_gpu_count]
        self.avail_gpu = set(avail_gpu_list)

        self.local_models = {i: None for i in self.avail_gpu}

        self.gpu_assignment = {id: -1 for id in range(self.client_cnt)}
        self.gpu_threads = {id: None for id in self.avail_gpu}
        self.client_inactive_cv = {id: threading.Condition() for id in range(self.client_cnt)}
        self.client_inactive = {id: True for id in range(self.client_cnt)}
        self.client_checkin_cv = {id: threading.Condition() for id in range(self.client_cnt)}
        #self.gpu_locks = [threading.Lock() for _ in range(4)] # 1 lock for each GPU
        #self.avail_lock = set()
        self.running_threads = 0
        self.round_accuracy = [0] * client_cnt
        self.completed_runs = 0
        self.synchronization_period = self.client_cnt * 5
        self.log_dump = []

        self.flop_total = 0
        self.bytes_xfer_total = 0
        self.checkedin = 0
        self.checkin_store = {}
        self.client_age = {}

        self.log_counter = 0

    def gpu_avail(self):
        return len(self.avail_gpu) > 0

    def client_done(self, id):
        return self.client_inactive[id]

    def execute_plan(self, u_ids, model, local_lr, pretrained_state_dict, datasets, eval_args, loc_rounds=None, base_batch_flops=None, test_data_sample=None):
        self.u_ids = u_ids
        program_counter = 0
        execution_flag = True

        self.model = model
        for i in self.avail_gpu:
            self.local_models[i] = copy.deepcopy(model)

        while execution_flag:
            print(f"pc: {program_counter}")
            if program_counter < len(self.plan):
                command = self.plan[program_counter]
                op = command[0]
                cur_id = command[1]
                if self.staleness_aware:
                    age = command[2]
                else: 
                    age = None
                    
                if loc_rounds is None:
                    loc_rounds = command[2] # Outdated code
                if op == "e":
                    self.client_age[cur_id] = age

                    dataset = datasets[cur_id % len(datasets)]
 
                    with self.fl_instance.lock:
                        if self.simaware:
                            co_distr = self.client_distr[cur_id]
                            self.fl_instance.param_library.checkout(cur_id, distr=co_distr, simfavor=self.simfavor)
                        elif self.staleness_aware:
                            self.fl_instance.param_library.checkout(cur_id, age=age)
                        else:
                            self.fl_instance.param_library.checkout(cur_id)
                        print(f"{cur_id} checkout") 
                    with self.gpu_available_cond:
                        self.gpu_available_cond.wait_for(self.gpu_avail)
                        assigned_gpu = self.avail_gpu.pop()
                        self.gpu_assignment[cur_id] = assigned_gpu 
                        
                        thread = threading.Thread(target=self.train, args=(self.local_models[assigned_gpu], local_lr, pretrained_state_dict, dataset, cur_id, self.fl_instance, assigned_gpu, loc_rounds, base_batch_flops, test_data_sample))
                        self.gpu_threads[assigned_gpu] = thread
                    with self.client_inactive_cv[cur_id]:
                        self.client_inactive[cur_id] = False   
                   
                    self.running_threads += 1
                    self.gpu_threads[assigned_gpu].start() 
                else:
                    #client_gpu = self.gpu_assignment[cur_id]
                    #with self.client_checkin_cv[cur_id]:
                    #    self.client_checkin_cv[cur_id].notify_all()
                    

                    with self.client_inactive_cv[cur_id]:
                        self.client_inactive_cv[cur_id].wait_for(lambda: self.client_done(cur_id))

                        #self.avail_gpu.add(client_gpu)
                        self.gpu_assignment[cur_id] = -1   

                        # Do other processing for check-in?

                        self.running_threads -= 1
                        self.completed_runs += 1

                        with self.fl_instance.lock:
                            self.checkedin += 1
                            cur_checkins = self.checkedin
                            if self.simaware:
                                #index = self.staleness_counter[cur_id]
                                ci_distr = self.client_distr[cur_id]
                                self.fl_instance.param_library.checkin(cur_id, self.checkin_store[cur_id]["params"], distr=ci_distr)
                                #self.staleness_counter[cur_id] += 1
                            elif self.staleness_aware:
                                self.fl_instance.param_library.checkin(cur_id, self.checkin_store[cur_id]["params"], age=age)
                            else:
                                self.fl_instance.param_library.checkin(cur_id, self.checkin_store[cur_id]["params"])
                            print(f"{cur_id} checkin")

                            flops = self.checkin_store[cur_id]["flops"]
                            bytes = self.checkin_store[cur_id]["bytes_transfer"]
                            train_acc = self.checkin_store[cur_id]["train acc"]
                            logs = self.checkin_store[cur_id]["batch_log"]

                            #valid_logs = self.checkin_store[cur_id]["valid_log"]

                            if COS_FLAG:
                                cos_avg, cos_avg_w = self.fl_instance.param_library.get_cosine_avg()
                                print(f"Avg: {cos_avg}, Avg_W: {cos_avg_w}")

                            del self.checkin_store[cur_id]
                            #wandb.log({"flops": flops, "bytes_transfer": bytes, "checkins": cur_checkins, "Train acc": train_acc, "Cos Avg": cos_avg, "Cos Avg W": cos_avg_w}, step=cur_checkins)
                            wandb.log({"flops": flops, "bytes_transfer": bytes, "checkins": cur_checkins, "Train acc": train_acc}, step=cur_checkins)

                            # Logging local loss, currently bugged to lose old data if kept
                            #if self.checkedin % BATCH_LOG_FREQ == 1: 
                            #    for idx, l in enumerate(logs):
                            #        loc_id = l['id']
                            #        loc_loss = l['loss']
                            #        loc_acc = l['accuracy']
                            #        batch_cnt = l['batch']
                            #        wandb.log({f"loc/{loc_id}_loss": loc_loss, f"loc/{loc_id}_acc": loc_acc, f"loc/{loc_id}_batch": batch_cnt, "loc/step": cur_checkins+idx}) #, step=cur_checkins + idx)

                            e_rank_list = eval_args["rank_list"]
                            trained_count = 99999999
                            for l in self.fl_instance.param_library.lora_prefixes:
                                trained_count = min(trained_count, len([i for i in self.fl_instance.param_library.param_pool_ref[l] if i.active]))
                            e_rank_list = [r for r in e_rank_list if r <= trained_count]


                        if self.checkedin % LOG_FREQ == 0:
                            with self.gpu_available_cond:
                                self.gpu_available_cond.wait_for(self.gpu_avail)
                                acquired_gpu = self.avail_gpu.pop()
                                self.gpu_assignment[cur_id] = assigned_gpu 
                                eval_device = torch.device(f'cuda:{acquired_gpu}')
                            
                            model_class = eval_args["model_class"]
                            model_name = eval_args["model_name"]
                            valid_loader = eval_args["valid_loader"]
                            num_classes = eval_args["num_classes"]

                            eval_logs = evaluate(model_class, model_name, num_classes, eval_device, valid_loader, pretrained_state_dict, self.fl_instance, e_rank_list, settings["enable_stats"], full_rank=True) # Do not use stats
                    
                            for entry in eval_logs:
                                enable_stats = entry["enable_stats"]
                                #e = entry["rank"]
                                e = self.fl_instance.param_library.active_count
                                acc = entry["accuracy"]
                                loss = entry["loss"]

                                log_str = f"Eval Valid Epoch accuracy (use stats: {enable_stats}) - rank {e}: {acc}, Epoch loss: {loss}"
                                print(log_str)
                                with open(train_log, "a") as log_file:
                                    log_file.write(log_str + "\n")
                                use_stats_str = "BN" if enable_stats else "NoBN"
                                
                                wandb.log({f"Valid/acc": acc, "Eval rank": e}, step=cur_checkins)

                                if e in LOGGER.eval_ranks:
                                    LOGGER.record(e, acc.item(), self.bytes_xfer_total, self.flop_total)

                            for rank in LOGGER.eval_ranks:
                                LOGGER.write(rank)

                                # TODO Disable test eval for now
#                             eval_test_logs = evaluate(model_class, model_name, num_classes, eval_device, test_data_sample, pretrained_state_dict, self.fl_instance, e_rank_list, True)
#                             for entry in eval_test_logs:
#                                 enable_stats = entry["enable_stats"]
#                                 e = entry["rank"]
#                                 acc = entry["accuracy"]
#                                 loss = entry["loss"]
# 
#                                 log_str = f"Eval Test Epoch accuracy (use stats: {enable_stats}) - rank {e}: {acc}, Epoch loss: {loss}"
#                                 print(log_str)
#                                 with open(train_log, "a") as log_file:
#                                     log_file.write(log_str + "\n")
#                                 use_stats_str = "BN" if enable_stats else "NoBN"
#                                 wandb.log({f"Test/{use_stats_str}/rank_{e}/acc": acc, "Eval rank": e}, step=cur_checkins)
# 


                            with self.gpu_available_cond:
                                self.avail_gpu.add(acquired_gpu)
                                self.gpu_assignment[cur_id] = -1
                                self.gpu_available_cond.notify()

            program_counter += 1
            if program_counter >= len(self.plan):
                execution_flag = False

    def train(self, model, local_lr, pretrained_state_dict, dataset, u_id, fl_instance, assigned_gpu, local_rounds, base_batch_flops=None, test_data_sample=None):
        with self.client_inactive_cv[u_id]:
            id = u_id
            #id = self.i_uids[u_id]

            assign_device = torch.device(f'cuda:{assigned_gpu}' if torch.cuda.is_available() else 'cpu')

            with fl_instance.lock:
                local_model = self.local_models[assigned_gpu]
                #local_model = copy.deepcopy(model)
                local_model_sd = lora.lora_state_dict(self.model)
                #local_model_sd = copy.deepcopy(self.model.state_dict()) 
                checkout_state_dict = fl_instance.param_library.construct_tensor(id, local_model_sd)

                transfer_model = {k: v for k,v in checkout_state_dict.items() if "lora_stat" not in k}
                self.bytes_xfer_total += get_size_transfer_model(transfer_model, dtype=DTYPE) # Download

                local_model.load_state_dict(checkout_state_dict, strict=False)
                local_model.load_state_dict(pretrained_state_dict, strict=False) 
                lora.mark_only_lora_as_trainable(local_model)
                local_model.train()
                local_model = local_model.to(assign_device)

            orig_model_params = copy.deepcopy(lora.lora_state_dict(local_model))

            # Client trainers
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, local_model.parameters()), lr=local_lr)
            #optimizer = optim.Adam(local_model.parameters(), lr=local_lr)
            scheduler = StepLR(optimizer, step_size=1, gamma=settings["gamma"]) # I forgot to use scheduler

            #layers = get_lora_layers(local_model)

            cum_correct = 0.0
            round_loss = 0.0
            count = 0
            # Each local iteration only trains one batch as we did previously
            counter = 0
            refresh = 0
            batch_logs = []

            loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True)

            #print("BEFORE:")
            #import builtins
            #params = list(filter(lambda p: p.requires_grad, local_model.parameters()))
            #seen = set()
            #for p in params:
            #    if builtins.id(p) in seen:
            #        print(f"DUPLICATE in filtered params: {builtins.id(p)}, shape: {p.shape}")
            #    seen.add(builtins.id(p))
            #print(f"Total filtered params: {len(params)}")
            #print(f"Unique filtered params: {len(seen)}") 
            #layer = local_model.transformer.blocks[0].attn.proj_q
            #print(builtins.id(layer.lora_A), layer.lora_A.shape)
            #print(builtins.id(layer.lora_B), layer.lora_B.shape)
            #for p in optimizer.param_groups[0]['params'][:4]:
            #    print(builtins.id(p), p.shape)
            #for p in optimizer.param_groups[0]['params']:
            #    print(p.shape)

            #print("AFTER:")
            #layer = local_model.transformer.blocks[0].attn.proj_q
            #print(builtins.id(layer.lora_A), layer.lora_A.shape)
            #print(builtins.id(layer.lora_B), layer.lora_B.shape)
            #for p in optimizer.param_groups[0]['params'][:4]:
           #     print(builtins.id(p), p.shape)
            
            # After make_private
            #for p in optimizer.param_groups[0]['params']:
            #    print(p.shape)

            it = cycle(loader)

            #for p in optimizer.param_groups[0]['params']:
            #    print(f"optimizer param id: {__builtins__['id'](p)}, shape: {p.shape}")

            for counter in range(local_rounds):
                #if refresh == 0:
                #    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True)
                #it = iter(loader)
                #refresh = len(loader)
                #nxt_batch = next(it)
                #refresh -= 1
                #batches.append(nxt_batch)

                inputs, labels = next(it)
                inputs = inputs.to(assign_device)
                labels = labels.to(assign_device) 

                optimizer.zero_grad()
                
                output = local_model(inputs)
                _, preds = torch.max(output, 1)

                # Prox
                # NOTE: this sums the plain (unsquared) L2 norm of each parameter
                # tensor's delta, not the squared norm (lambda/2) * ||P - P0||^2_2
                # described in the paper (Algorithm 1) / standard FedProx.
                # Identified after the experiments were run; applied identically
                # to every proximal-term user in this codebase (LEAN's own prox
                # term here, and every FedProx/FLoRAProx baseline), so
                # comparisons between them stay internally consistent. The
                # correction was deliberately not applied retroactively, to
                # avoid introducing an inconsistency between already-run and
                # re-run experiments. If this is ever switched to the properly
                # squared form, the prescribed lambda should be reduced
                # accordingly -- the squared norm is generally much larger in
                # magnitude than this unsquared sum for the same parameter
                # delta, so a comparable regularization strength needs a
                # smaller weight. Debugging of the squared version used
                # lambda in the ballpark of 1e-4 to 3e-5, well below the 3e-3
                # default used above.
                if USE_PROX:
                    prox_term = 0.0
                    for name, param in local_model.named_parameters():
                        if name in orig_model_params:
                            #if "lora_B" not in name:
                            #   continue
                            #delta = param - orig_model_params[name]
                            #prox_term += delta.pow(2).sum() #torch.sum(delta**2)
                            prox_term += torch.linalg.vector_norm(param - orig_model_params[name].detach().to(assign_device), ord=2)
#                    for k in orig_model_params:
#                        w_t = orig_model_params[k]
#                        w = local_model.state_dict()[k]
#                        prox_term += (w-w_t).norm(2)

                    loss = criterion(output, labels) #+ (mu_prox/2) * prox_term
                    #print("Init loss: ", loss.item())
                    #print("prox_loss ", prox_term)
                    loss += (mu_prox/2) * prox_term
                else:
                    loss = criterion(output, labels)

                loss.backward()

                optimizer.step()
                batch_loss = loss.item() * inputs.size(0)
                batch_corrects = torch.sum(preds == labels.data)

                #round_loss += batch_loss
                #round_correct += batch_corrects
                #count += inputs.size(0)

                round_loss = batch_loss / inputs.size(0)
                cum_correct += batch_corrects.double()
                count += inputs.size(0)
                round_accuracy = batch_corrects.double() / inputs.size(0)
                cum_accuracy = cum_correct / count
                #round_accuracy = round_correct.double() / count
                #round_loss = round_loss / count

                if counter % 20 == 0: 
                    log_str = f"Train accuracy {counter}, client {u_id}: {cum_accuracy}, loss: {round_loss}"
                    print(log_str)
                    # TODO Thread safe logging
                    with open(train_log, "a") as train_l:
                        train_l.write(log_str + "\n")

                    batch_logs.append({
                        "id": u_id,
                        "batch": counter,
                        "accuracy": cum_accuracy,
                        "loss": round_loss
                    })

            #with torch.no_grad():
            #    epoch_val_accuracy = 0
            #    epoch_val_loss = 0
            #    for data, label in test_data_sample:
            #        data = data.to(assign_device)
            #        label = label.to(assign_device)
            #        
            #        val_output,_ = local_model(data)
            #        val_loss = criterion(val_output, label)

            #        acc = (val_output.argmax(dim=1) == label).float().mean()
            #        epoch_val_accuracy += acc / len(test_data_sample)
            #        epoch_val_loss += val_loss / len(test_data_sample)

            #        val_loss = criterion(val_output, label)

            #    valid_data = {"valid_loss": epoch_val_loss, "valid_acc": epoch_val_accuracy}

            del orig_model_params

            print(f"Train accuracy client {u_id}: {cum_accuracy}, loss: {round_loss}")

            self.round_accuracy[id] = cum_accuracy.item()

            local_model = local_model.to(cpu_device)
            checkin_params = lora.lora_state_dict(local_model) #copy.deepcopy(lora.lora_state_dict(local_model))

            with self.gpu_available_cond:
                self.avail_gpu.add(assigned_gpu)
                #self.gpu_assignment[id] = -1
                self.gpu_available_cond.notify_all()

            #local_model = local_model.to(assign_device)

            with fl_instance.lock:
                #fl_instance.param_library.checkin(id, checkin_params)
                
                self.flop_total += base_batch_flops * local_rounds

                transfer_model = {k: v for k,v in checkin_params.items() if "lora_stat" not in k}
                self.bytes_xfer_total += get_size_transfer_model(transfer_model, dtype=DTYPE) # Upload

                del transfer_model

                #self.checkedin += 1
                self.checkin_store[id] = {
                    "flops": self.flop_total,
                    "bytes_transfer": self.bytes_xfer_total,
                    "train acc": cum_accuracy.item(),
                    #"checkins": self.checkedin,
                    "params": checkin_params,
                    "batch_log": batch_logs
                    #"valid_log": valid_data
                }
                #wandb.log({"flops": self.flop_total, "checkins": self.checkedin, "Train acc": round_accuracy.item()}, step=self.checkedin)
                #"Train acc": round_accuracy, "epoch": counter, "client id": u_id}

                #print(fl_instance.param_library.param_pool_len)

            
            #with self.client_inactive_cv[id]:
            self.client_inactive[id] = True
            self.client_inactive_cv[id].notify()



