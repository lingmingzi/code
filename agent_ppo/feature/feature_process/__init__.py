#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
新版 FeatureProcess - 对接 ObsBuilder
保留原有的 rule-based action mask 辅助功能
"""

from agent_ppo.feature.feature_process.hero_process import HeroProcess
from agent_ppo.feature.feature_process.organ_process import OrganProcess
from agent_ppo.feature.obs_builder import ObsBuilder


class FeatureProcess:
    def __init__(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)
        # 新版 ObsBuilder (完整特征)
        self.obs_builder = ObsBuilder()

    def reset(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)
        self.obs_builder.reset()

    def process_feature(self, observation):
        """
        主入口: 构建新版完整特征向量
        由 agent.observation_process 调用
        """
        return self.obs_builder.get_observation(observation)

    def process_organ_feature(self, frame_state):
        """保持向后兼容: 原有 7 维特征"""
        return self.organ_process.process_vec_organ(frame_state)

    def process_hero_feature(self, frame_state):
        """保持向后兼容: 原有 3 维特征"""
        return self.hero_process.process_vec_hero(frame_state)
