#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
新版模型 - 分实体子模块化编码器架构

模型架构:
  Feature Input (2601 dims)
    ├─ Hero Encoder ×2     → 128
    ├─ Soldier Encoder ×8   → 32×8 → max-pool → 32×2
    ├─ Organ Encoder ×2     → 64
    ├─ Crab Encoder ×1      → 16
    ├─ Bullet Encoder ×10   → 16×10 → max-pool → 16×2
    └─ Global Context (8)
  Concat (312) → MLP → LSTM(512) → Heads
"""

import torch
import torch.nn as nn
from torch.nn import ModuleDict
import numpy as np
from typing import List

from agent_ppo.conf.conf import DimConfig, Config
from agent_ppo.feature.feature_dim import FeatureDim


def make_fc_layer(in_features: int, out_features: int, use_bias: bool = True):
    fc = nn.Linear(in_features, out_features, bias=use_bias)
    nn.init.orthogonal(fc.weight)
    if use_bias:
        nn.init.zeros_(fc.bias)
    return fc


class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super().__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module(f"{name}_fc{i + 1}", fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module(f"{name}_non_linear{i + 1}", non_linearity())

    def forward(self, data):
        return self.fc_layers(data)


class PositionEncoder(nn.Module):
    """位置编码器: 125 → 64 → 32"""
    def __init__(self, input_dim=125, hidden=64, output_dim=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.mlp(x)


class UnitEncoder(nn.Module):
    """单位通用编码器: 36 → 32 → 16"""
    def __init__(self, input_dim=36, hidden=32, output_dim=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.mlp(x)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        # ===== feature configure parameter =====
        self.model_name = Config.NETWORK_NAME
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.m_learning_rate = Config.INIT_LEARNING_RATE_START
        self.m_var_beta = Config.BETA_START
        self.log_epsilon = Config.LOG_EPSILON
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.is_reinforce_task_list = Config.IS_REINFORCE_TASK_LIST
        self.min_policy = Config.MIN_POLICY
        self.clip_param = Config.CLIP_PARAM
        self.restore_list = []
        self.var_beta = self.m_var_beta
        self.learning_rate = self.m_learning_rate
        self.target_embed_dim = Config.TARGET_EMBED_DIM
        self.cut_points = [value[0] for value in Config.data_shapes]
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST
        self.feature_dim = Config.SERI_VEC_SPLIT_SHAPE[0][0]
        self.legal_action_dim = np.sum(Config.LEGAL_ACTION_SIZE_LIST)
        self.lstm_hidden_dim = Config.LSTM_UNIT_SIZE

        # ===== 各实体维度 (来自 FeatureDim) =====
        self.dim_hero_raw = DimConfig.DIM_HERO_RAW
        self.dim_soldier_raw = DimConfig.DIM_SOLDIER_RAW
        self.dim_organ_raw = DimConfig.DIM_ORGAN_RAW
        self.dim_bullet_raw = DimConfig.DIM_BULLET_RAW
        self.dim_crab_raw = DimConfig.DIM_CRAB_RAW
        self.dim_global_raw = DimConfig.DIM_GLOBAL_RAW

        self.dim_hero_encoded = DimConfig.DIM_HERO_ENCODED
        self.dim_soldier_encoded = DimConfig.DIM_SOLDIER_ENCODED
        self.dim_organ_encoded = DimConfig.DIM_ORGAN_ENCODED
        self.dim_crab_encoded = DimConfig.DIM_CRAB_ENCODED
        self.dim_bullet_encoded = DimConfig.DIM_BULLET_ENCODED

        self.n_soldier_per_side = FeatureDim.N_SOLDIER_PER_SIDE
        self.n_bullet_hero = FeatureDim.N_BULLET_HERO
        self.n_bullet_organ = FeatureDim.N_BULLET_ORGAN

        # ===== 共享编码器 =====
        self.position_encoder = PositionEncoder(125, 64, 32)
        self.unit_encoder = UnitEncoder(36, 32, 16)

        # ===== Hero Encoder =====
        dim_hero_in = 32 + 16 + FeatureDim.DIM_HERO_SPECIFIC
        self.hero_encoder = MLP([dim_hero_in, 256, 128, 64], "hero_mlp", non_linearity_last=True)
        self.hero_frd_fc = make_fc_layer(64, self.dim_hero_encoded)
        self.hero_emy_fc = make_fc_layer(64, self.dim_hero_encoded)

        # ===== Soldier Encoder =====
        dim_soldier_in = 32 + 16 + FeatureDim.DIM_SOLDIER_SPECIFIC
        self.soldier_encoder = MLP([dim_soldier_in, 128, 64, 32], "soldier_mlp", non_linearity_last=True)
        self.soldier_frd_fc = make_fc_layer(32, self.dim_soldier_encoded)
        self.soldier_emy_fc = make_fc_layer(32, self.dim_soldier_encoded)

        # ===== Organ Encoder =====
        dim_organ_in = 32 + 16 + FeatureDim.DIM_ORGAN_SPECIFIC
        self.organ_encoder = MLP([dim_organ_in, 128, 64, 32], "organ_mlp", non_linearity_last=True)
        self.organ_frd_fc = make_fc_layer(32, self.dim_organ_encoded)
        self.organ_emy_fc = make_fc_layer(32, self.dim_organ_encoded)

        # ===== Crab Encoder =====
        self.crab_encoder = MLP([FeatureDim.DIM_CRAB, 64, 32], "crab_mlp")
        self.crab_fc = make_fc_layer(32, self.dim_crab_encoded)

        # ===== Bullet Encoder =====
        self.bullet_encoder = MLP([self.dim_bullet_raw, 64, 32], "bullet_mlp", non_linearity_last=True)
        self.bullet_hero_fc = make_fc_layer(32, self.dim_bullet_encoded)
        self.bullet_organ_fc = make_fc_layer(32, self.dim_bullet_encoded)

        # ===== Concat Layer (312 → 512) =====
        self.dim_concat = (
            self.dim_hero_encoded * 2 +
            self.dim_soldier_encoded * 2 +
            self.dim_organ_encoded * 2 +
            self.dim_crab_encoded +
            self.dim_bullet_encoded * 2 +
            self.dim_global_raw
        )
        self.concat_mlp = MLP([self.dim_concat, self.lstm_unit_size], "concat_mlp", non_linearity_last=True)

        # ===== LSTM =====
        self.lstm = torch.nn.LSTM(
            input_size=self.lstm_unit_size,
            hidden_size=self.lstm_unit_size,
            num_layers=1, bias=True, batch_first=True,
            dropout=0, bidirectional=False,
        )

        # ===== Output Heads =====
        self.label_mlp = ModuleDict({
            f"hero_label{i}_mlp": MLP(
                [self.lstm_unit_size, 256, self.label_size_list[i]],
                f"hero_label{i}_mlp",
            )
            for i in range(len(self.label_size_list))
        })
        self.value_mlp = MLP([self.lstm_unit_size, 256, 1], "hero_value_mlp")
        self.lstm_tar_embed_mlp = make_fc_layer(self.lstm_unit_size, self.target_embed_dim)
        self.target_embed_mlp = make_fc_layer(self.target_embed_dim, self.target_embed_dim, use_bias=False)

    # ============================================================
    # 特征拆分
    # ============================================================

    def _split_features(self, feature_vec: torch.Tensor):
        dim_h, dim_s, dim_o = self.dim_hero_raw, self.dim_soldier_raw, self.dim_organ_raw
        dim_b, dim_c, dim_g = self.dim_bullet_raw, self.dim_crab_raw, self.dim_global_raw
        Ns, Nb = self.n_soldier_per_side, self.n_bullet_hero
        idx = 0
        hero_frd = feature_vec[:, idx:idx + dim_h]; idx += dim_h
        hero_emy = feature_vec[:, idx:idx + dim_h]; idx += dim_h
        soldiers_frd = [feature_vec[:, idx + i * dim_s:idx + (i + 1) * dim_s] for i in range(Ns)]; idx += dim_s * Ns
        soldiers_emy = [feature_vec[:, idx + i * dim_s:idx + (i + 1) * dim_s] for i in range(Ns)]; idx += dim_s * Ns
        organ_frd = feature_vec[:, idx:idx + dim_o]; idx += dim_o
        organ_emy = feature_vec[:, idx:idx + dim_o]; idx += dim_o
        bullets_hero = [feature_vec[:, idx + i * dim_b:idx + (i + 1) * dim_b] for i in range(Nb)]; idx += dim_b * Nb
        bullet_organ = feature_vec[:, idx:idx + dim_b]; idx += dim_b
        crab = feature_vec[:, idx:idx + dim_c]; idx += dim_c
        global_ctx = feature_vec[:, idx:idx + dim_g]
        return (hero_frd, hero_emy, soldiers_frd, soldiers_emy,
                organ_frd, organ_emy, bullets_hero, bullet_organ, crab, global_ctx)

    def _encode_hero(self, x):
        pos_enc = self.position_encoder(x[:, :125])
        unit_enc = self.unit_encoder(x[:, 125:161])
        return self.hero_encoder(torch.cat([pos_enc, unit_enc, x[:, 161:]], dim=-1))

    def _encode_soldier(self, x):
        pos_enc = self.position_encoder(x[:, :125])
        unit_enc = self.unit_encoder(x[:, 125:161])
        return self.soldier_encoder(torch.cat([pos_enc, unit_enc, x[:, 161:]], dim=-1))

    def _encode_organ(self, x):
        pos_enc = self.position_encoder(x[:, :125])
        unit_enc = self.unit_encoder(x[:, 125:161])
        return self.organ_encoder(torch.cat([pos_enc, unit_enc, x[:, 161:]], dim=-1))

    def _max_pool(self, encoded_list):
        stacked = torch.stack(encoded_list, dim=1)
        return stacked.max(dim=1).values

    # ============================================================
    # Forward
    # ============================================================

    def forward(self, data_list, inference=False):
        feature_vec, lstm_hidden_init, lstm_cell_init = data_list

        (hero_frd, hero_emy, soldiers_frd, soldiers_emy,
         organ_frd, organ_emy, bullets_hero, bullet_organ,
         crab, global_ctx) = self._split_features(feature_vec)

        hero_frd_out = self.hero_frd_fc(self._encode_hero(hero_frd))
        hero_emy_out = self.hero_emy_fc(self._encode_hero(hero_emy))

        soldier_frd_out = self.soldier_frd_fc(self._max_pool([self._encode_soldier(s) for s in soldiers_frd]))
        soldier_emy_out = self.soldier_emy_fc(self._max_pool([self._encode_soldier(s) for s in soldiers_emy]))

        organ_frd_out = self.organ_frd_fc(self._encode_organ(organ_frd))
        organ_emy_out = self.organ_emy_fc(self._encode_organ(organ_emy))

        crab_out = self.crab_fc(self.crab_encoder(crab))

        bullet_hero_out = self.bullet_hero_fc(
            self._max_pool([self.bullet_encoder(b) for b in bullets_hero]))
        bullet_organ_out = self.bullet_organ_fc(self.bullet_encoder(bullet_organ))

        concat = torch.cat([
            hero_frd_out, hero_emy_out,
            soldier_frd_out, soldier_emy_out,
            organ_frd_out, organ_emy_out,
            crab_out, bullet_hero_out, bullet_organ_out,
            global_ctx,
        ], dim=-1)

        fc_out = self.concat_mlp(concat)
        fc_reshaped = fc_out.reshape(-1, self.lstm_time_steps, self.lstm_unit_size)

        lstm_init = [lstm_hidden_init.unsqueeze(0), lstm_cell_init.unsqueeze(0)]
        lstm_outputs, state = self.lstm(fc_reshaped, lstm_init)
        lstm_hidden_output, lstm_cell_output = state[0], state[1]
        lstm_flat = lstm_outputs.reshape(-1, self.lstm_unit_size)

        result_list = []
        for i in range(len(self.label_size_list)):
            result_list.append(self.label_mlp[f"hero_label{i}_mlp"](lstm_flat))
        result_list.append(self.value_mlp(lstm_flat))

        logits = torch.flatten(torch.cat(result_list[:-1], 1), start_dim=1)
        value = result_list[-1]

        if inference:
            return [logits, value, lstm_cell_output, lstm_hidden_output]
        else:
            return result_list

    def compute_loss(self, data_list, rst_list):
        seri_vec = data_list[0].reshape(-1, self.data_split_shape[0])
        usq_reward = data_list[1].reshape(-1, self.data_split_shape[1])
        usq_advantage = data_list[2].reshape(-1, self.data_split_shape[2])
        usq_is_train = data_list[-3].reshape(-1, self.data_split_shape[-3])

        usq_label_list = data_list[3 : 3 + len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_label_list[shape_index] = (
                usq_label_list[shape_index].reshape(-1, self.data_split_shape[3 + shape_index]).long()
            )

        old_label_probability_list = data_list[3 + len(self.label_size_list) : 3 + 2 * len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            old_label_probability_list[shape_index] = old_label_probability_list[shape_index].reshape(
                -1, self.data_split_shape[3 + len(self.label_size_list) + shape_index]
            )

        usq_weight_list = data_list[3 + 2 * len(self.label_size_list) : 3 + 3 * len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_weight_list[shape_index] = usq_weight_list[shape_index].reshape(
                -1,
                self.data_split_shape[3 + 2 * len(self.label_size_list) + shape_index],
            )

        # squeeze tensor
        # 压缩张量
        reward = usq_reward.squeeze(dim=1)
        advantage = usq_advantage.squeeze(dim=1)
        label_list = []
        for ele in usq_label_list:
            label_list.append(ele.squeeze(dim=1))
        weight_list = []
        for weight in usq_weight_list:
            weight_list.append(weight.squeeze(dim=1))
        frame_is_train = usq_is_train.squeeze(dim=1)

        label_result = rst_list[:-1]

        value_result = rst_list[-1]

        _, split_feature_legal_action = torch.split(
            seri_vec,
            [
                np.prod(self.seri_vec_split_shape[0]),
                np.prod(self.seri_vec_split_shape[1]),
            ],
            dim=1,
        )
        feature_legal_action_shape = list(self.seri_vec_split_shape[1])
        feature_legal_action_shape.insert(0, -1)
        feature_legal_action = split_feature_legal_action.reshape(feature_legal_action_shape)

        legal_action_flag_list = torch.split(feature_legal_action, self.label_size_list, dim=1)

        # loss of value net
        # 值网络的损失
        fc2_value_result_squeezed = value_result.squeeze(dim=1)
        self.value_cost = 0.5 * torch.mean(torch.square(reward - fc2_value_result_squeezed), dim=0)
        new_advantage = reward - fc2_value_result_squeezed
        self.value_cost = 0.5 * torch.mean(torch.square(new_advantage), dim=0)

        # for entropy loss calculate
        # 用于熵损失计算
        label_probability_list = []

        epsilon = 1e-5

        # policy loss: ppo clip loss
        # 策略损失：PPO剪辑损失
        self.policy_cost = torch.tensor(0.0)
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                final_log_p = torch.tensor(0.0)
                boundary = torch.pow(torch.tensor(10.0), torch.tensor(20.0))
                one_hot_actions = nn.functional.one_hot(label_list[task_index].long(), self.label_size_list[task_index])

                legal_action_flag_list_max_mask = (1 - legal_action_flag_list[task_index]) * boundary

                label_logits_subtract_max = torch.clamp(
                    label_result[task_index]
                    - torch.max(
                        label_result[task_index] - legal_action_flag_list_max_mask,
                        dim=1,
                        keepdim=True,
                    ).values,
                    -boundary,
                    1,
                )

                label_exp_logits = (
                    legal_action_flag_list[task_index] * torch.exp(label_logits_subtract_max) + self.min_policy
                )

                label_sum_exp_logits = label_exp_logits.sum(1, keepdim=True)

                label_probability = 1.0 * label_exp_logits / label_sum_exp_logits
                label_probability_list.append(label_probability)

                policy_p = (one_hot_actions * label_probability).sum(1)
                policy_log_p = torch.log(policy_p + epsilon)
                old_policy_p = (one_hot_actions * old_label_probability_list[task_index] + epsilon).sum(1)
                old_policy_log_p = torch.log(old_policy_p)
                final_log_p = final_log_p + policy_log_p - old_policy_log_p
                ratio = torch.exp(final_log_p)
                clip_ratio = ratio.clamp(0.0, 3.0)

                surr1 = clip_ratio * advantage
                surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
                temp_policy_loss = -torch.sum(
                    torch.minimum(surr1, surr2) * (weight_list[task_index].float()) * frame_is_train
                ) / torch.maximum(torch.sum((weight_list[task_index].float()) * frame_is_train), torch.tensor(1.0))

                self.policy_cost = self.policy_cost + temp_policy_loss

        # cross entropy loss
        # 交叉熵损失
        current_entropy_loss_index = 0
        entropy_loss_list = []
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                temp_entropy_loss = -torch.sum(
                    label_probability_list[current_entropy_loss_index]
                    * legal_action_flag_list[task_index]
                    * torch.log(label_probability_list[current_entropy_loss_index] + epsilon),
                    dim=1,
                )

                temp_entropy_loss = -torch.sum(
                    (temp_entropy_loss * weight_list[task_index].float() * frame_is_train)
                ) / torch.maximum(torch.sum(weight_list[task_index].float() * frame_is_train), torch.tensor(1.0))

                entropy_loss_list.append(temp_entropy_loss)
                current_entropy_loss_index = current_entropy_loss_index + 1
            else:
                temp_entropy_loss = torch.tensor(0.0)
                entropy_loss_list.append(temp_entropy_loss)

        self.entropy_cost = torch.tensor(0.0)
        for entropy_element in entropy_loss_list:
            self.entropy_cost = self.entropy_cost + entropy_element

        self.entropy_cost_list = entropy_loss_list

        self.loss = self.value_cost + self.policy_cost + self.var_beta * self.entropy_cost

        return self.loss, [
            self.loss,
            [self.value_cost, self.policy_cost, self.entropy_cost],
        ]

    def set_train_mode(self):
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.train()

    def set_eval_mode(self):
        self.lstm_time_steps = 1
        self.eval()


def make_fc_layer(in_features: int, out_features: int, use_bias=True):
    fc_layer = nn.Linear(in_features, out_features, bias=use_bias)

    nn.init.orthogonal(fc_layer.weight)
    if use_bias:
        nn.init.zeros_(fc_layer.bias)

    return fc_layer


class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super(MLP, self).__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module("{0}_fc{1}".format(name, i + 1), fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module("{0}_non_linear{1}".format(name, i + 1), non_linearity())

    def forward(self, data):
        return self.fc_layers(data)
