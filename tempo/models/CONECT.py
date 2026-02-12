import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn import MultiheadAttention
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2Block
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
from transformers import BertTokenizer, BertModel
from einops import rearrange
from tempo.layers.Embed import DataEmbedding
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from peft import get_peft_config, PeftModel, PeftConfig, get_peft_model, LoraConfig, TaskType
from tempo.utils.rev_in import RevIn
from tempo.layers.Embed import DataEmbedding_inverted, PositionalEmbedding
from tempo.layers.SelfAttention_Family import FullAttention, AttentionLayer

class ImportanceMask_SharedMLP(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):  # x: [B, L, N]
        B, L, N = x.shape
        x = x.reshape(B * L * N, 1)
        mask = self.mlp(x)  # [B*L*N, 1]
        mask = mask.view(B, L, N)
        return mask

class ImportanceMask_InputGumbel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def sample_gumbel(self, shape, eps=1e-20):
        U = torch.rand(shape, device=self.encoder[0].weight.device)
        return -torch.log(-torch.log(U + eps) + eps)

    def forward(self, x):
        B, L, N = x.shape
        
        # Aggregate temporal info (mean over L)
        x_summary = x.mean(dim=1)  # [B, N]
        
        logits = self.encoder(x_summary)  # [B, N]
        
        noise = self.sample_gumbel(logits.shape)
        y = logits + noise
        mask = torch.sigmoid(y / self.temperature)  # [B, N]
        
        mask = mask.unsqueeze(1).expand(-1, L, -1)  # [B, L, N]
        return mask

class CONECT(nn.Module):
    
    def __init__(self, configs, device):
        super(CONECT, self).__init__()
        self.is_gpt = True
        self.patch_size = configs.patch_size
        self.freeze = True
        self.pretrain = True
        self.base_gpt = False
        self.stride = configs.stride
        self.gpt_layers = configs.gpt_layers
        self.module_expert = 2
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1

        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride)) 
        self.patch_num += 1
        self.glb_num = configs.glb_num

        n_vars = configs.n_vars
        self.k = configs.k_num
        
        self.patch_embedding = PatchEmbedding(configs.seq_len, n_vars, configs.d_model, configs.patch_size, self.stride, configs.dropout, self.glb_num)
        self.sequence_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                   configs.dropout)
        self.T = 1
        
        if self.is_gpt:
            if self.base_gpt:
                self.gpt2 = GPT2Model.from_pretrained('gpt2', output_attentions=True, output_hidden_states=True)  # loads a pretrained GPT-2 base model
                self.gpt2.h = self.gpt2.h[:self.gpt_layers]
            else:
                print("------------------Context GPT------------------")
                config_set = GPT2Config.from_pretrained(
                    'gpt2', 
                    n_layer = self.gpt_layers,
                    output_attentions=True, 
                    output_hidden_states=True)
                gpt2 = GPT2Model.from_pretrained('gpt2', config=config_set)
                self.gpt2 = GPT2WithContext(gpt2.config, sequence_length=self.patch_num+self.T, module_num_experts=self.module_expert, module_flag=False, module_share=True, inherit_context_attn=False)
                self.gpt2.load_state_dict(gpt2.state_dict(), strict=False)

                if self.gpt2.inherit_context_attn:
                    for i in range(self.gpt2.config.num_hidden_layers):
                        self.gpt2.context_attn_layers[i].load_state_dict(self.gpt2.h[i].attn.state_dict())
                        self.gpt2.context_lns_pre[i].load_state_dict(self.gpt2.h[i].ln_1.state_dict())

            print("gpt2 = {}".format(self.gpt2))
        
        self.in_layer = nn.Linear(configs.patch_size, configs.d_model)
        self.out_layer = nn.Linear(configs.d_model * (self.patch_num), configs.pred_len)
        
        if self.freeze and self.pretrain:
            for i, (name, param) in enumerate(self.gpt2.named_parameters()):
                if 'ln' in name or 'wpe' in name:
                    param.requires_grad = True
                elif 'module' in name or 'context_lns_pre' in name or 'context_lns_post' in name:   # 'context_attn_layers' in name 
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        config = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.1,
        )

        self.projection = nn.Sequential(
            nn.Linear(n_vars - 1, 512),
            nn.ReLU(),
            nn.Linear(512, n_vars - 1)
        )
        
        self.sem_layer = ImportanceMask_SharedMLP()  # ImportanceMask_InputGumbel(n_vars - 1)

        for layer in (self.gpt2, self.in_layer, self.out_layer, self.patch_embedding, self.sequence_embedding, self.projection, self.sem_layer):
            layer.train()
        
        self.cnt = 0

        self.rev_in = RevIn(num_features=7) # channel independent
        self.revin = False
        self.norm = False
        self.last_M_causal = None

    def patchify_projection(self, B_time: torch.Tensor,patch_size: int,stride: int,mode: str = "mean",) -> torch.Tensor:
        if B_time.dim() != 3:
            raise ValueError(f"B_time must be [B,L,N], got {tuple(B_time.shape)}")
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be positive")
        if mode not in {"mean", "max"}:
            raise ValueError("mode must be 'mean' or 'max'")

        B, L, N = B_time.shape
        if L < patch_size:
            raise ValueError(f"L={L} must be >= patch_size={patch_size}")

        x = B_time.transpose(1, 2)  # [B, N, L]
        x = F.pad(x, pad=(0, stride), mode="replicate")  # [B, N, L+stride]
        x = x.unfold(dimension=2, size=patch_size, step=stride)  # [B, N, Lp, P]

        # pool over patch_size -> [B, N, Lp]
        if mode == "mean":
            x = x.mean(dim=-1)
        else:
            x = x.max(dim=-1).values

        # back to [B, Lp, N]
        return x.transpose(1, 2)

    def forward(self, x_enc, itr, mask, text_x, x_mark_enc):
        mask_text = mask[:,:,-1:]
        mask = mask[:,:,:-1]
        x_enc = x_enc * mask
        x_aux = x_enc[..., :-1]

        # learned mask
        M_imp = self.sem_layer(x_aux)              # [B, L, N]
        M_imp = M_imp * mask[:, :, :-1]
        M_causal = M_imp
        k = self.k
        M_imp_masked = M_imp.masked_fill(mask[:, :, :-1] == 0, float("-inf"))
        topk_idx = torch.topk(M_imp_masked, k=k, dim=-1, largest=True).indices  # [B, L, k]

        M_topk = torch.zeros_like(M_imp, dtype=x_aux.dtype)                      # [B,L,N]
        M_topk.scatter_(-1, topk_idx, 1.0)
        M_topk = M_topk * mask[:, :, :-1]                                     
        
        # get emb
        z_c = M_topk * x_aux                                                     # [B,L,N]
        z_s = (1.0 - M_topk) * x_aux
        z_s = z_s * mask[:, :, :-1]   
        # send to late stage
        B_patch = self.patchify_projection(M_imp, patch_size=self.patch_size, stride=self.stride, mode="mean")
        
        x = x_enc[..., -1:]
        B, L, M = x.shape
        z_c = self.projection(z_c)
        z_s = self.projection(z_s)

        if self.revin:   
            x = self.rev_in(x, 'norm')
        else:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False)+ 1e-5).detach() 
            x /= stdev
        
        if self.norm:
            zmeans = z_out.mean(1, keepdim=True).detach()
            z_out = z_out - zmeans
            zstdev = torch.sqrt(torch.var(z_out, dim=1, keepdim=True, unbiased=False)+ 1e-5).detach() 
            z_out /= zstdev

        if self.norm:
            x = rearrange(x, 'b l m -> b m l')
            x = self.padding_patch_layer(x)
            x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)   # patch_size=16, stride=8 
            x = rearrange(x, 'b m n p -> (b m) n p')
            x_tar = self.in_layer(x)    # [28, 12, 768]
        else:
            # Get Emb
            en_embed, n_vars = self.patch_embedding(x.permute(0, 2, 1))
            en_embed = en_embed.reshape(B, n_vars, en_embed.shape[-2], en_embed.shape[-1])
            target_emb = en_embed[:, -1, :, :].unsqueeze(1)
            # Get feature emb
            cov_emb, _ = self.patch_embedding(z_c.permute(0, 2, 1))
            x_tar = target_emb.reshape(B, target_emb.shape[-2], target_emb.shape[-1])
            x_con = cov_emb
        if self.is_gpt:
            outputs = self.gpt2(inputs_embeds=x_tar, context=x_con, bias_external=B_patch)['last_hidden_state']

        outputs = self.out_layer(outputs.reshape(B, -1))
        outputs = rearrange(outputs, '(b m) l -> b l m', b=B)
        if self.revin:
            outputs = self.rev_in(outputs, 'denorm')
        else:
            stdev = stdev[:,:,-1].unsqueeze(-1)
            means = means[:,:,-1].unsqueeze(-1)
            outputs = outputs * stdev
            outputs = outputs + means
        
        # counterfactual
        cov_emb_s, _ = self.patch_embedding(z_s.permute(0, 2, 1))
        x_con_s = cov_emb_s
        if self.is_gpt:
            outputs_s = self.gpt2(inputs_embeds=x_tar, context=x_con_s, bias_external=B_patch)['last_hidden_state']

        outputs_s = self.out_layer(outputs_s.reshape(B, -1))
        outputs_s = rearrange(outputs_s, '(b m) l -> b l m', b=B)
        if self.revin:
            outputs_s = self.rev_in(outputs_s, 'denorm')
        else:
            outputs_s = outputs_s * stdev
            outputs_s = outputs_s + means
        
        valid_mask = mask[:, :, :-1]
        L_ent = self.entropy_loss_from_logits(M_imp, valid_mask, mode="min")

        self.last_M_causal = M_causal
        return outputs, outputs_s, L_ent, 0.0

    def entropy_loss_from_logits(self, logits, valid_mask, eps=1e-12, mode="min"):
        """
        logits:     [B, L, N]  (M_imp before topk)
        valid_mask: [B, L, N]  (1 valid, 0 invalid)

        mode:
        - "min": minimize entropy (encourage peaky / confident selection) => return +H
        - "max": maximize entropy (encourage diverse / exploratory)       => return -H
        """
        # mask invalid entries to -inf so softmax ignores them
        masked = logits.masked_fill(valid_mask == 0, float("-inf"))
        p = torch.softmax(masked, dim=-1)  # [B,L,N]

        # avoid log(0)
        logp = torch.log(p.clamp_min(eps))
        H = -(p * logp).sum(dim=-1)        # [B,L]

        H = H.mean()
        return H if mode == "min" else -H

    def info_nce_loss(self, z_c, z_s, tau=0.01):
        B, L, N = z_c.size()
        z_c = F.normalize(z_c, dim=-1)
        z_s = F.normalize(z_s, dim=-1)

        sim = torch.einsum('bln,brn->blr', z_c, z_s)  # [B, L, L]
        pos = torch.diagonal(sim, dim1=-2, dim2=-1)  # [B, L]

        neg = sim.masked_fill(torch.eye(L, device=z_c.device).bool().unsqueeze(0), float('-inf'))
        logits = torch.cat([pos.unsqueeze(-1), neg], dim=-1) / tau
        labels = torch.zeros(B, L, dtype=torch.long, device=z_c.device)

        return F.cross_entropy(logits.view(B*L, -1), labels.view(B*L))

    def mutual_information_loss(self, z_c, z_s, tau=0.1):
        """
        InfoNCE-style mutual information approximation.
        - z_c, z_s: (B, L, N)
        - tau: temperature
        """
        B, L, N = z_c.shape

        z_c_norm = F.normalize(z_c, dim=-1)
        z_s_norm = F.normalize(z_s, dim=-1)

        sim_matrix = torch.einsum('bln,brn->blr', z_c_norm, z_s_norm)  # (B, L, L)
        pos_sim = torch.diagonal(sim_matrix, dim1=-2, dim2=-1)         # (B, L)

        neg_sim = sim_matrix.clone()
        mask = torch.eye(L, device=z_c.device).unsqueeze(0)
        neg_sim = neg_sim.masked_fill(mask.bool(), float('-inf'))

        logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1) / tau  # (B, L, L+1)
        labels = torch.zeros(B, L, dtype=torch.long, device=z_c.device)

        loss = F.cross_entropy(logits.view(B * L, -1), labels.view(B * L))
        return loss

class MultiheadAttentionModel(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MultiheadAttentionModel, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, query, key, value):
        # query, key, value should have shape [batch_size, seq_len, embed_dim]
        output, _ = self.attention(query, key, value)
        return output

class TransformerModel(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers, dropout=0.1):
        super(TransformerModel, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)

    def forward(self, query, key, value):
        # query, key, value should have shape [batch_size, seq_len, embed_dim]
        # Here we concatenate query, key, and value assuming they are aligned
        src = torch.cat((query, key, value), dim=1)
        output = self.transformer_encoder(src)
        return output

class ExpertModule(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, input_dim//64)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(input_dim//64, input_dim)

    def forward(self, x):
        return self.fc2(self.activation(self.fc(x)))

class FrequencyRangeSelector(nn.Module):
    def __init__(self, num_experts, sequence_length):
        super().__init__()
        self.num_experts = num_experts
        self.sequence_length = sequence_length
        self.ranges = self._generate_frequency_ranges()

    def _generate_frequency_ranges(self):
        step = self.sequence_length // self.num_experts
        return [(i * step, (i + 1) * step) for i in range(self.num_experts)]

    def forward(self, freq_input, expert_index):
        mask = torch.zeros_like(freq_input, dtype=torch.bool)
        start, end = self.ranges[expert_index]
        mask[:, start:end, :] = True
        return freq_input * mask

class DFTNet(nn.Module):
    def __init__(self, num_experts, input_dim, sequence_length):
        super().__init__()
        self.num_experts = num_experts
        self.sequence_length = sequence_length
        self.experts = nn.ModuleList([ExpertModule(input_dim) for _ in range(num_experts)])
        self.range_selector = FrequencyRangeSelector(num_experts, sequence_length)
        self.gate_network = nn.Linear(input_dim * 2, num_experts)  # gating network
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, target, context):
        # Fourier transform
        target_freq = torch.fft.fft(target, dim=1)  # [B, L, D]
        context_freq = torch.fft.fft(context, dim=2)  # [B, M, L, D]

        # Compute expert weights with the gate
        target_mean = target_freq.mean(dim=1)  # [B, D]
        context_mean = context_freq.mean(dim=(1, 2))  # [B, D]
        target_mean = torch.abs(target_mean)  # magnitude
        context_mean = torch.abs(context_mean)
        gate_input = torch.cat([target_mean, context_mean], dim=-1)  # [B, 2 * D]
        gate_weights = self.softmax(self.gate_network(gate_input))  # [B, num_experts]

        # Each expert processes its assigned frequency range
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            freq_range = self.range_selector(target_freq, i)  # select the frequency range
            freq_range = torch.abs(freq_range)  # [B, L, D]
            expert_outputs.append(expert(freq_range))  # expert output

        # Weighted fusion of expert outputs
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [B, num_experts, L, D]
        fused_output = torch.einsum('bnld,bn->bld', expert_outputs, gate_weights)  # [B, L, D]

        # Transform back to the time domain
        target_reconstructed = torch.fft.ifft(fused_output, dim=1).real  # [B, L, D]
        return target_reconstructed


class ContextAttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(ContextAttentionPooling, self).__init__()
        self.pool_proj = nn.Linear(input_dim, 1)

    def forward(self, context):
        """
        context: [B, N, L, D]
        """
        B, N, L, D = context.shape
        context_flat = context.view(B, N*L, D)  # flatten [B, N*L, D]

        scores = torch.tanh(self.pool_proj(context_flat))  # [B, N*L, 1]
        weights = torch.softmax(scores, dim=1)             # [B, N*L, 1]

        pooled = (context_flat * weights).sum(dim=1)       # [B, D]
        pooled = pooled.unsqueeze(1).expand(-1, L, -1)     # [B, L, D]

        return pooled

class CrossModule(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_heads=4, dropout=0.1):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.d_k = hidden_dim // n_heads

        self.query_proj = nn.Linear(input_dim, hidden_dim)
        self.key_proj   = nn.Linear(input_dim, hidden_dim)
        self.value_proj = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(input_dim)

    def forward(self, query, key_value, bias_external=None, return_attn=False):
        """
        query: [B, Lq, D]
        key_value: [B, Lk, D]
        bias_external (optional): [B, Lq, Lk] or [B, 1, Lk] or [B, H, Lq, Lk]
        """
        B, Lq, D = query.shape
        Lk = key_value.shape[1]

        Q = self.query_proj(query).view(B, Lq, self.n_heads, self.d_k).transpose(1, 2)  # [B,H,Lq,d]
        K = self.key_proj(key_value).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)  # [B,H,Lk,d]
        V = self.value_proj(key_value).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)  # [B,H,Lk,d]

        attn_scores = (Q @ K.transpose(-2, -1)) / (self.d_k ** 0.5)

        if bias_external.dim() == 3:   
            bias_external = bias_external.unsqueeze(1)
        attn_scores = attn_scores + bias_external

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output  = (self.dropout(attn_weights) @ V)               # [B,H,Lq,d]
        attn_output  = attn_output.transpose(1, 2).contiguous().view(B, Lq, -1)  # [B,Lq,hidden]
        attn_output  = self.ln(attn_output + query)

        if return_attn:
            return attn_output, attn_weights
        return attn_output

class ContextAwareModulation(nn.Module):
    def __init__(self, input_dim, mode='per_time_step', use_con=False):
        super().__init__()
        self.input_dim = input_dim
        self.use_con = use_con
        self.mode = mode

        if mode == 'per_time_step':
            self.modulation_proj = nn.Linear(input_dim, 1)  # [B, L, 1]
        elif mode == 'global_scalar':
            self.modulation_proj = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Linear(input_dim, 1)
            )  # [B, 1]
        elif mode == 'context_summary':
            self.context_proj = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Linear(input_dim, input_dim)
            )  # [B, L, D] -> [B, L, D]
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, context_to_hidden, context):
        """
        Args:
            context_to_hidden: Tensor of shape [B, L, D]
        Returns:
            modulated: Tensor of shape [B, L, D]
        """
        if self.use_con:
            modulate_input = context.mean(dim=1)
        else:
            modulate_input = context_to_hidden
        
        if self.mode == 'per_time_step':
            scalar = torch.sigmoid(self.modulation_proj(modulate_input))  # [B, L, 1]
            modulated = context_to_hidden * (1 + scalar)  # [B, L, D]
        
        elif self.mode == 'global_scalar':
            context_summary = modulate_input.mean(dim=1)  # [B, D]
            scalar = torch.sigmoid(self.modulation_proj(context_summary))  # [B, 1]
            modulated = context_to_hidden * (1 + scalar.unsqueeze(1))  # [B, L, D]
        
        elif self.mode == 'context_summary':
            context_summary = modulate_input.mean(dim=1, keepdim=True)  # [B, 1, D]
            modulation_vector = torch.sigmoid(self.context_proj(context_summary))  # [B, 1, D]
            modulated = context_to_hidden * (1 + modulation_vector)  # [B, L, D]
        
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        #self.scalar = scalar
        return modulated

class ContextCrossModule(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_heads=3, dropout=0.1):
        super(ContextCrossModule, self).__init__()
        self.hidden_to_context = CrossModule(input_dim, hidden_dim, n_heads, dropout)

        self.modulation_proj = nn.Linear(input_dim, input_dim)
        self.final_proj = nn.Linear(input_dim, input_dim)
        self.ln_final = nn.LayerNorm(input_dim)
        self.modulation = ContextAwareModulation(input_dim, "global_scalar", True) # per_time_step global_scalar context_summary 

    def forward(self, hidden_states, context, bias_external):
        B, N, L, D = context.shape
        # set context
        context_flat = context.mean(dim=2)  # [B, N, D]
        modulated_context_to_hidden = self.modulation(hidden_states,context)
        enhanced_hidden = self.hidden_to_context(modulated_context_to_hidden, context_flat, bias_external)
        # Final fusion
        output = enhanced_hidden
        output = self.ln_final(output + hidden_states)
        return output

class GPT2WithContext(GPT2Model):
    def __init__(self, config: GPT2Config, sequence_length, module_num_experts=4, module_flag=False, module_share=True, inherit_context_attn=True):
        super().__init__(config)
        #print("////////////////////////////////////////////////GPT2WithContext Init///////////////////////////////////////")
        self.module_flag = module_flag
        self.module_share = module_share
        self.inherit_context_attn = inherit_context_attn
        d_model = config.hidden_size
        
        self.context_attn_layers = nn.ModuleList([GPT2Attention(config, is_cross_attention=False) 
                                                for _ in range(config.num_hidden_layers)])
        
        self.context_lns_pre = nn.ModuleList([nn.LayerNorm(d_model, eps=config.layer_norm_epsilon) for _ in range(config.num_hidden_layers)])
        self.context_lns_post = nn.ModuleList([nn.LayerNorm(d_model, eps=config.layer_norm_epsilon) for _ in range(config.num_hidden_layers)])

        self.cross_model = ContextCrossModule(input_dim=d_model, hidden_dim=d_model)
            
        self.module_lns_tar = nn.ModuleList([nn.LayerNorm(d_model, eps=config.layer_norm_epsilon) for _ in range(config.num_hidden_layers)])
        self.module_lns_con = nn.ModuleList([nn.LayerNorm(d_model, eps=config.layer_norm_epsilon) for _ in range(config.num_hidden_layers)])

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        context=None, 
        bias_external=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds")

        if input_ids is not None:
            input_shape = input_ids.size()
            batch_size = input_ids.size(0)
        else:
            input_shape = inputs_embeds.size()[:-1]
            batch_size = inputs_embeds.size(0)
        
        if past_key_values is None:
            past_key_values = tuple([None] * len(self.h))
        
        if use_cache is None:
            use_cache = self.config.use_cache

        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        
        # position_embeds = self.wpe(position_ids) if position_ids is not None else self.wpe(torch.arange(input_shape[1]).unsqueeze(0).to(inputs_embeds.device))

        if position_ids is None:
            position_ids = torch.arange(input_shape[1], dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(input_shape[:2])
        position_embeds = self.wpe(position_ids)

        if token_type_ids is not None:
            token_type_embeds = self.wte(token_type_ids)
        else:
            token_type_embeds = 0

        hidden_states = inputs_embeds + position_embeds + token_type_embeds
        hidden_states = self.drop(hidden_states)

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        presents = () if use_cache else None

        for i, block in enumerate(self.h):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            
            residual = hidden_states
            hidden_states = block.ln_1(hidden_states)
            attn_outputs = block.attn(
                hidden_states,
                layer_past=past_key_values[i],
                attention_mask=attention_mask,
                head_mask=head_mask[i] if head_mask is not None else None,
                use_cache=use_cache,
                output_attentions=output_attentions
            )
            attn_output = attn_outputs[0]   # [B, seq_len, d_model]
            hidden_states = residual + attn_output
            
            if True:
                if False: # optional
                    B, n_vars, seq_len, D = context.size()
                    # Flatten n_vars * seq_len
                    context_reshaped = context.reshape(B*n_vars, seq_len, D)
                    context_residual = context_reshaped
                    context_reshaped = self.context_lns_pre[i](context_reshaped)  # LN before context attn
                    context_attn_outputs = self.context_attn_layers[i](
                        context_reshaped,
                        layer_past=None, 
                        attention_mask=None,
                        head_mask=None,
                        use_cache=False,
                        output_attentions=output_attentions
                    )
                    context_attn_output = context_attn_outputs[0]  # [B, n_vars*seq_len, D]
                    context_attn_output = self.context_lns_post[i](context_attn_output) # LN after context attn
                    context_reshaped = context_attn_output + context_residual
                    # reshape
                    context = context_reshaped.reshape(B, n_vars, seq_len, D)

                residual = hidden_states
                hidden_states = self.module_lns_tar[i](hidden_states)
                context = self.module_lns_con[i](context)
                module_output = self.cross_model(hidden_states, context, bias_external) + residual
                residual = module_output
                module_output = block.ln_2(module_output)
                feed_forward_hidden_states = block.mlp(module_output)
                hidden_states = feed_forward_hidden_states + residual
            else:
                residual = hidden_states
                hidden_states = block.ln_2(hidden_states)
                feed_forward_hidden_states = block.mlp(hidden_states)
                hidden_states = feed_forward_hidden_states + residual
            
            if use_cache:
                presents = presents + (attn_outputs[1],)

            if output_attentions:
                all_attentions = all_attentions + (attn_outputs[-1],)

        hidden_states = self.ln_f(hidden_states)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if return_dict:
            return BaseModelOutputWithPastAndCrossAttentions(
                last_hidden_state=hidden_states,
                past_key_values=presents,
                hidden_states=all_hidden_states,
                attentions=all_attentions,
            )
        else:
            return hidden_states, presents, all_hidden_states, all_attentions

class PatchEmbedding(nn.Module):
    def __init__(self, seq_len, n_vars, d_model, patch_size, stride, dropout, glb_num=1, alignment=False, map_first=False, glb_first=False, n_expter=3, agg_type="linear"):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.stride = stride

        self.patch_num = (self.seq_len - self.patch_size) // self.stride + 1
        self.patch_num += 1
        self.L = self.patch_num
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.flag = False
        self.glb_num = glb_num
        self.value_embedding = nn.Linear(patch_size, d_model)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, glb_num, d_model))
        self.glb_token2 = nn.Parameter(torch.randn(1, n_vars, glb_num, patch_size))
        self.position_embedding = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)
        self.alignment = alignment
        self.map_first = map_first
        self.glb_first = glb_first
        self.module_model_1 = MoE(input_dim=d_model, output_dim=d_model, num_experts=n_expter, hidden_dim=d_model//4, L=self.L+glb_num, agg_type=agg_type)
        self.module_model_2 = MoE(input_dim=patch_size, output_dim=d_model, num_experts=n_expter, hidden_dim=d_model//4, L=self.L+glb_num, agg_type=agg_type)
        self.module_model_3 = MoE(input_dim=patch_size, output_dim=d_model, num_experts=n_expter, hidden_dim=d_model//4, L=self.L, agg_type=agg_type)

        self.projector = TensorProjector(patch_size, d_model, n_vars, mode="shared")     # shared last_separate separate

    def forward(self, x):
        # x=[4, 7, 96]
        n_vars = x.shape[1]

        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

        if self.flag:
            if self.glb_num > 0:
                x = self.value_embedding(x)
                x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))   
                glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))            
                x = torch.cat([x, glb], dim=2)                               
                x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3])) 
                temp = self.position_embedding(x)                            
                x = x + temp
            else:
                x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
                x = self.value_embedding(x)
                temp = self.position_embedding(x)
                x = x + temp
        else:
            x = self.projector(x)
        return x, n_vars

class TensorProjector(nn.Module):
    def __init__(self, patch_sizes, dim, n_var, mode="shared"):
        """
        Tensor projector with three modes:
        1. "shared": All n_var share the same Linear layer.
        2. "last_separate": The last n_var uses a separate Linear layer, others share one Linear.
        3. "separate": Each n_var uses its own Linear layer.

        Args:
            patch_sizes (int): Input feature size.
            dim (int): Output feature size.
            n_var (int): Number of variables (n_var in the input tensor).
            mode (str): Mode of projection ("shared", "last_separate", "separate").
        """
        super(TensorProjector, self).__init__()
        self.mode = mode
        self.n_var = n_var

        if mode == "shared":
            # Shared Linear for all n_var
            self.shared_linear = nn.Linear(patch_sizes, dim)
        elif mode == "last_separate":
            # Shared Linear for all except the last one, separate Linear for the last
            self.shared_linear = nn.Linear(patch_sizes, dim)
            self.last_linear = nn.Linear(patch_sizes, dim)
        elif mode == "separate":
            # Separate Linear for each n_var
            self.linears = nn.ModuleList([nn.Linear(patch_sizes, dim) for _ in range(n_var)])
        else:
            raise ValueError("Invalid mode. Choose from 'shared', 'last_separate', or 'separate'.")

    def forward(self, x):
        """
        Project input tensor based on the selected mode.

        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, n_var, patch_num, patch_sizes].

        Returns:
            torch.Tensor: Projected tensor of shape [batch_size, n_var, patch_num, dim].
        """
        batch_size, n_var, patch_num, patch_sizes = x.shape
        if self.mode == "shared":
            # Apply shared Linear to all n_var
            x = self.shared_linear(x.reshape(-1, patch_sizes)).reshape(batch_size, n_var, patch_num, -1)
        elif self.mode == "last_separate":
            # Apply shared Linear to all except the last n_var
            shared_x = x[:, :-1].reshape(-1, patch_sizes)  # Combine all except the last variable
            last_x = x[:, -1].reshape(-1, patch_sizes)  # Last variable
            shared_out = self.shared_linear(shared_x).reshape(batch_size, n_var - 1, patch_num, -1)
            last_out = self.last_linear(last_x).reshape(batch_size, 1, patch_num, -1)
            x = torch.cat([shared_out, last_out], dim=1)
        elif self.mode == "separate":
            # Apply separate Linear to each n_var
            projected = [self.linears[i](x[:, i, :, :].reshape(-1, patch_sizes)) for i in range(n_var)]
            x = torch.stack([p.reshape(batch_size, patch_num, -1) for p in projected], dim=1)
        return x


class MoE(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts, hidden_dim, L, agg_type):
        super(MoE, self).__init__()
        print(">>>MoE Init")
        self.num_experts = num_experts
        self.L = L
        self.input_dim = input_dim  # This should match the size of the input feature vector (e.g., 256)
        
        if agg_type=="linear":
            print(">>linear")
            self.experts = nn.ModuleList([nn.Sequential(
                nn.Linear(input_dim, output_dim)
            ) for _ in range(num_experts)])
        else:
            self.experts = nn.ModuleList([nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)])
        
        # [batch_size, L * input_dim]
        self.gate = nn.Sequential(
            nn.Linear(input_dim * L, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        batch_size, L, _ = x.size()
        
        x_flat = x.reshape(batch_size, -1)  # Flatten to [batch_size, L * input_dim]

        gate_outputs = self.gate(x_flat)    # [batch_size, num_experts]
        
        expert_outputs = []
        for i in range(self.num_experts):
            expert_output = self.experts[i](x)  # (batch_size, L, output_dim)
            expert_outputs.append(expert_output.unsqueeze(2))
        
        expert_outputs = torch.cat(expert_outputs, dim=2)  # (batch_size, L, num_experts, output_dim)
        
        gate_outputs = gate_outputs.unsqueeze(1).unsqueeze(-1)  # (batch_size, 1, num_experts, 1)
        weighted_sum = torch.sum(expert_outputs * gate_outputs, dim=2)  # (batch_size, L, output_dim)
        
        return weighted_sum

'''

# 使用示例
if __name__ == "__main__":
    config = GPT2Config()
    model = GPT2WithContext(config, module_num_experts=4)
    for name, param in model.named_parameters():
        if 'module' not in name and 'context_attn_layers' not in name and 'context_lns_pre' not in name and 'context_lns_post' not in name:
            param.requires_grad = False

    input_ids = torch.randint(0, config.vocab_size, (2, 10))
    context = torch.randn(2, 5, 10, config.hidden_size)  # [B, n_vars, P+1, d_model]
    outputs = model(input_ids, context=context)

    print(outputs.last_hidden_state.shape)  # [2, 10, d_model]
'''