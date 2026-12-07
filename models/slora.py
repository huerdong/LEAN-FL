import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.nn.utils import prune
import torch.optim as optim
import copy
from tqdm import tqdm

def print_trainable_parameters(model: nn.Module) -> None:
    """
    Prints a summary of all trainable parameters in a PyTorch model, 
    including their name, shape, total count, and a percentage of total parameters.
    
    Args:
        model (nn.Module): The PyTorch model to inspect.
    """
    total_params = 0
    trainable_params = 0
    
    # --- 1. Iterate and Print Trainable Parameters ---
    print(f"## ⚙️ Trainable Parameters in {model.__class__.__name__} ⚙️")
    print("-" * 50)
    
    trainable_list = []
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            trainable_list.append((name, tuple(param.shape), param.numel()))
            
    # Print the detailed list
    if not trainable_list:
        print("No trainable parameters found.")
    else:
        # Create a header for the table
        header = f"| {'Name':<30} | {'Shape':<20} | {'Count (M)':<15} |"
        print(header)
        print("|" + "-" * (len(header) - 2) + "|")
        
        # Print each row
        for name, shape, count in trainable_list:
            count_in_millions = count / 1_000_000
            print(f"| {name:<30} | {str(shape):<20} | {count_in_millions:^15.4f} |")
        
    print("-" * 50)
    
    # --- 2. Print Summary Statistics ---
    
    # Ensure total_params is not zero to avoid division by zero
    if total_params > 0:
        trainable_percent = (trainable_params / total_params) * 100
    else:
        trainable_percent = 0.0

    print(f"| {'Total Parameters':<40} | {total_params:,} |")
    print(f"| {'Trainable Parameters':<40} | {trainable_params:,} |")
    print(f"| {'Non-trainable Parameters':<40} | {(total_params - trainable_params):,} |")
    print(f"| {'Trainable %':<40} | {trainable_percent:.2f}% |")
    print("-" * 50)

def mark_lora_as_not_trainable_and_weight_is(model: nn.Module, prefixes):
    weights = [f"{p}.weight" for p in prefixes]
    for n, p in model.named_parameters():
        if n not in weights:
            p.requires_grad = False
        #if 'lora_' in n: # This might not be necessary but should be explicitly done
        #    p.requires_grad = False
        else:
            p.requires_grad = True

class SLoRA:
    # SLoRA Trainer
    # Only for the pre-training step
    
    def __init__(self, model, lora_prefixes, client_datasets, train_gpu=0, lr=3e-4):
        self.prefixes = lora_prefixes
        self.local_updates = {}
        for p in lora_prefixes:
            self.local_updates[p] = []
  
        self.dataset = client_datasets
   
        self.model = copy.deepcopy(model)
        self.model.train()
        self.orig_state_dict = model.state_dict()
        self.update_state_dict = copy.deepcopy(self.orig_state_dict)
        
        self.train_gpu = torch.device(f"cuda:{train_gpu}" if torch.cuda.is_available() else "cpu")
        
        self.cpu_device = torch.device('cpu')
        
        self.lr = lr
        
        self.model.to(self.cpu_device)
   
    # Default sparsity is the one used in SLoRA paper
    def train_global(self, client_ids, epochs, sparsity=0.1):
        # Disable lora and only train weights
        mark_lora_as_not_trainable_and_weight_is(self.model, self.prefixes)
        #print_trainable_parameters(self.model)
        
        for e in range(epochs):
            for id in client_ids:
                weight_dict = self.train_local(id, sparsity)
                
                for p in self.prefixes:
                    w = f"{p}.weight_orig" 
                    self.local_updates[p].append(weight_dict[w])
            
            for p in self.prefixes:
                w = f"{p}.weight" 
                stack = torch.stack(self.local_updates[p], dim=0)
                self.update_state_dict[w] = torch.sum(stack, dim=0).divide(len(client_ids))
   
                self.local_updates[p] = []
    
    # SLoRA paper has clients train exactly one epoch
    def train_local(self, id, sparsity, ep=1):
        dataset = self.dataset[id]
        
        sparsity_masks = {}
        for p in self.prefixes:
            w = f"{p}.weight" 
            shape = self.update_state_dict[w].shape
            sparsity_masks[p] = torch.rand(shape) < sparsity

        train_model = copy.deepcopy(self.model)
        train_model.load_state_dict(self.update_state_dict) # Load basic stuff
       
        for module_name, module in train_model.named_modules():
            if module_name in self.prefixes:
                prune.custom_from_mask(module, "weight", sparsity_masks[module_name])
        
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
   
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(train_model.parameters(), lr=self.lr)
       
        train_model.to(self.train_gpu)
       
       
        for e in range(ep): 
            running_loss = 0.0
            for (inputs, labels) in dataloader:
                inputs, labels = inputs.to(self.train_gpu), labels.to(self.train_gpu) 
                
                optimizer.zero_grad()
                
                outputs, _ = train_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                
                optimizer.step()
        
                running_loss += loss.item() * inputs.size(0)
                #print(loss.item())
            
            epoch_loss = running_loss / len(dataloader.dataset)
            print(f"Ep {e} Client {id}: Loss {epoch_loss}")
        
        train_model.to(self.cpu_device) # Make sure it is back on cpu for arithmetic 
       
        return train_model.state_dict() 
    
    def svd(self, rank):
        svd_state_dict = {}
        
        for p in self.prefixes:
            lora_a = f"{p}.lora_A"
            lora_b = f"{p}.lora_B"  
            w = f"{p}.weight" 
        
            delta = self.update_state_dict[w] - self.orig_state_dict[w]
            
            U, S, Vh = torch.linalg.svd(delta)
            V = Vh.T 
            
            # Does this not work for non-square matrices? 
            Ur = U[:, :rank]
            Sr = S[:rank]
            A = V[:, :rank]
            B = torch.matmul(Ur, torch.diag(Sr))
            svd_state_dict[lora_a] = A.T # Our LoRA uses the transposes
            svd_state_dict[lora_b] = B
            
        return svd_state_dict

        