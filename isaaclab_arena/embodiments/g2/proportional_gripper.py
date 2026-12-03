# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A G2 gripper driven by one continuous value, as the data engine recorded the G2-Eval tasks' training data.

A copy of SimEngine's ``isaaclab_arena/utils/ramped_gripper.py`` ``ProportionalGripperAction``: +1 is the binary
term's open target, -1 its closed one, a value between them the target proportionally between. The data engine closes
in two phases, quickly to short of the object and then slowly onto it; a binary term snaps a -1 shut in one control
step instead, which throws a light object (a 6.6 g paper cup) out of the fingers.
"""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.utils.configclass import configclass


class ProportionalGripperAction(BinaryJointPositionAction):
    """Gripper action of one value: +1 the open target, -1 the closed one, a value between them proportionally."""

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        fraction = ((actions.clamp(-1.0, 1.0) + 1.0) * 0.5).reshape(-1, 1)
        self._processed_actions = self._close_command + fraction * (self._open_command - self._close_command)
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )


@configclass
class ProportionalGripperActionCfg(BinaryJointPositionActionCfg):
    """Configuration for ``ProportionalGripperAction``."""

    class_type: type = ProportionalGripperAction


def proportional_gripper(term: BinaryJointPositionActionCfg) -> ProportionalGripperActionCfg:
    """The binary gripper ``term`` driven by one value: +1 open, -1 closed, proportional between them."""
    return ProportionalGripperActionCfg(
        asset_name=term.asset_name,
        joint_names=list(term.joint_names),
        open_command_expr=dict(term.open_command_expr),
        close_command_expr=dict(term.close_command_expr),
    )
