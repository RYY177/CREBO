# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torchvision.transforms as T
import ray
import re

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment
from agent_system.environments.env_package.alfworld.eval_tasks import (
    FixedTaskEvaluation, fixed_game_environment, load_eval_tasks, validate_gamefile,
)

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]
# ALF_ITEM_LIST =

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward

class AlfworldWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds one environment instance.
    """
    
    def __init__(self, config, seed, base_env, fixed_gamefile=None, fixed_allow_repeats=False):
        self.fixed_gamefile = fixed_gamefile
        self.fixed_allow_repeats = fixed_allow_repeats
        self.fixed_reset_started = False
        if fixed_gamefile is not None:
            base_env = fixed_game_environment(base_env, fixed_gamefile)
        self.env = base_env.init_env(batch_size=1)  # Each worker holds only one sub-environment
        self.env.seed(seed)
        self.history_items={}
        self.location="middle of a room"
        self.holding="nothing"
        self.item_location={}
        self.history_list=[]
        self.done=False

    def _update_item_location(self, old_holding):
        obj=old_holding
        if obj=='nothing':
            obj=self.holding
        assert obj !='nothing', \
            f"old_holding {old_holding}, self.holding {self.holding}, obj {obj}, self.location {self.location}, self.history_list\n {self.history_list}"

        if obj not in self.item_location:
            assert self.holding==obj
            self.item_location[obj]={'old_location':self.location,'new_location':self.location}
        else:
            if old_holding==obj:
                self.item_location[obj]['new_location']=self.location
            elif self.holding==obj:
                self.item_location[obj]['new_location']=self.item_location[obj]['old_location']


    def _update_item_state(self, action, obs):
        """
        Update item state based on action content.
        Supports actions: heat, cool, clean, toggle, slice.
        """
        action = action.lower().strip()

        # Extract verb and target object, e.g. "heat mug 1"
        match = re.match(r"^(heat|cool|clean|slice)\s+([\w\s\d]+?)(?:\s+with\s+[\w\s\d]+)?$", action)
        if not match:
            return  # Not a target action, skip

        verb, obj = match.groups()
        obj = obj.strip()

        if verb not in obs:
            return
        # Initialize state record for this item
        if obj not in self.history_items:
            self.history_items[obj] = {
                "heated": False,
                "cooled": False,
                "cleaned": False,
                "slice": False
            }

        # Update state based on action
        if verb == "heat":
            self.history_items[obj]["heated"] = True
        elif verb == "cool":
            self.history_items[obj]["cooled"] = True
        elif verb == "clean":
            self.history_items[obj]["cleaned"] = True
        elif verb == "toggle":
            # Toggle action uses flip logic
            prev = self.history_items[obj]["toggled"]
            self.history_items[obj]["toggled"] = not prev
        elif verb == "slice":
            self.history_items[obj]["sliced"] = True

        # Optional: add keyword detection on obs to confirm operation success
        # e.g., if "you heat the mug" not in obs.lower(): revert
    

    def _update_position(self, action,obs):
        """
        Parse 'go to <location>' and record the agent's target position.
        """
        action = action.lower().strip()

        match = re.match(r"^go to\s+(.+)$", action)
        if not match:
            return  # Not a go to action

        target_location = match.group(1).strip()
        assert target_location in obs, \
            f"target_location {target_location} not in obs {obs}; action {action}, self.location {self.location}, self.history_list\n {self.history_list}"

        self.location=target_location

    def _update_held_items(self, action,obs):
        """
        Parse pick/place actions and update currently held items.
        """
        action = action.lower().strip()

        old_holding=self.holding

        ## ---------- 1. take action: add item to held_items ----------
        match_take = re.match(r"^take\s+(.+?)(?:\s+from\s+.+)?$", action)
        if match_take:
            obj = match_take.group(1).strip()
            assert self.holding=='nothing', \
                f"action {action}, obs {obs}, self.holding {self.holding}, self.location {self.location}, self.history_list\n {self.history_list}"
            if obj in obs:
                self.holding=obj

        ## ---------- 2. drop action: drop the item ----------
        match_drop = re.match(r"^drop\s+(.+)$", action)
        if match_drop:
            obj = match_drop.group(1).strip()
            if obj in obs:
                self.holding="nothing"

        ## ---------- 3. put / place action: place item down ----------
        match_put = re.match(r"^(put|place)\s+(.+?)\s+(?:in|on)\s+.+$", action)
        if match_put:
            obj = match_put.group(2).strip()
            if obj in obs:
                self.holding="nothing"

        ## ---------- 4. move action: move item ----------
        match_move = re.match(r"^move\s+(.+?)(?:\s+to\s+.+)?$", action)
        if match_move:
            obj = match_move.group(1).strip()
            assert self.holding==obj, \
                f"action {action}, obs {obs}, self.holding {self.holding}, self.location {self.location}, self.history_list\n {self.history_list}"
            if obj in obs:
                self.holding="nothing"
        
        if old_holding != self.holding:
            self._update_item_location(old_holding)


    def step(self, action):
        """Execute a step in the environment"""
        actions = [action] 
        obs, scores, dones, infos = self.env.step(actions)
        self.history_list.append((f"action:{action}",f"obs:{obs}",f"self.location: {self.location}",f"self.holding: {self.holding}",f"self.history_items: {self.history_items}",f"self.item_location: {self.item_location}"))
        if ("Nothing happens" not in obs[0]) and (not self.done):
            self._update_item_state(action,obs[0])
            self._update_position(action,obs[0])
            self._update_held_items(action,obs[0])
        self.done=dones[0]
        infos['observation_text'] = obs
        infos['obs_location']=[self.location]
        infos['obs_holding']=[self.holding]
        infos['items_info']=[self.history_items]
        infos['item_location']=[self.item_location]
        return obs, scores, dones, infos
    
    def reset(self):
        """Reset the environment"""
        if self.fixed_gamefile is not None:
            if self.fixed_reset_started and not self.fixed_allow_repeats:
                raise RuntimeError("A fixed ALFWorld worker permits exactly one reset")
            self.fixed_reset_started = True
        obs, infos = self.env.reset()
        if self.fixed_gamefile is not None:
            validate_gamefile(infos, self.fixed_gamefile)
        self.history_items={}
        self.location="middle of a room"
        self.holding="nothing"
        self.item_location={}
        self.history_list=[]
        self.done=False
        infos['obs_location']=[self.location]
        infos['obs_holding']=[self.holding]
        infos['items_info']=[self.history_items]
        infos['item_location']=[self.item_location]
        infos['observation_text'] = obs
        return obs, infos
    
    def getobs(self):
        """Get current observation image"""
        image = get_obs_image(self.env)
        image = image.cpu()  
        return image

class AlfworldEnvs(gym.Env):
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        self.num_processes = env_num * group_n
        self.group_n = group_n
        self.fixed_eval = None
        manifest_path = env_kwargs.get('eval_task_manifest')
        if env_kwargs.get('eval_records_path') and not manifest_path:
            raise ValueError("eval_records_path requires eval_task_manifest")
        if env_kwargs.get('eval_allow_repeats') and not manifest_path:
            raise ValueError("eval_allow_repeats requires eval_task_manifest")
        if manifest_path:
            if env_type != 'AlfredTWEnv':
                raise ValueError("Fixed ALFWorld task evaluation currently requires AlfredTWEnv")
            tasks = load_eval_tasks(
                manifest_path, base_env.game_files, eval_dataset=eval_dataset,
                is_train=is_train, env_num=env_num, group_n=group_n,
            )
            self.fixed_eval = FixedTaskEvaluation(
                tasks, env_kwargs.get('max_steps', 50), env_kwargs.get('eval_records_path'),
                allow_repeats=env_kwargs.get('eval_allow_repeats', False),
            )

        # Create Ray remote actors instead of processes
        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
        self.workers = []
        for i in range(self.num_processes):
            if self.fixed_eval is None:
                worker = env_worker.remote(config, seed + (i // self.group_n), base_env)
            else:
                worker = env_worker.remote(
                    config, seed + i, base_env, self.fixed_eval.tasks[i]['gamefile'],
                    self.fixed_eval.allow_repeats,
                )
            self.workers.append(worker)

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        if self.fixed_eval is not None:
            return self._step_fixed(actions)

        # Send step commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            future = worker.step.remote(actions[i])
            futures.append(future)

        # Collect results
        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        results = ray.get(futures)
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            rewards_list.append(compute_reward(info, self.multi_modal))

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def _step_fixed(self, actions):
        # Finished workers are never stepped again; the rollout loop still expects
        # a full batch, so their terminal observation is returned with zero reward.
        active = self.fixed_eval.active_indices()
        futures = [self.workers[i].step.remote(actions[i]) for i in active]
        results = dict(zip(active, ray.get(futures)))
        text_obs_list, rewards_list, dones_list, info_list = [], [], [], []
        for i in range(self.num_processes):
            if i in results:
                obs, scores, dones, batched_info = results[i]
                info = {key: value[0] for key, value in batched_info.items()}
                text_obs = obs[0]
                reward = compute_reward(info, self.multi_modal)
                done = self.fixed_eval.observe_step(i, info, reward, dones[0])
                self.prev_admissible_commands[i] = info['admissible_commands']
                if done:
                    self.fixed_eval.terminal_observations[i] = (text_obs, copy.deepcopy(info))
            else:
                text_obs, info = self.fixed_eval.terminal_observations[i]
                info = copy.deepcopy(info)
                reward, done = 0.0, True
            text_obs_list.append(text_obs)
            rewards_list.append(reward)
            dones_list.append(done)
            info_list.append(info)
        return text_obs_list, None, rewards_list, dones_list, info_list

    def reset(self):
        """
        Send the reset command to all workers at once and collect initial obs/info from each environment.
        """
        if self.fixed_eval is not None:
            self.fixed_eval.begin_reset()
        text_obs_list = []
        image_obs_list = []
        info_list = []

        # Send reset commands to all workers
        futures = []
        for worker in self.workers:
            future = worker.reset.remote()
            futures.append(future)

        # Collect results
        results = ray.get(futures)
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0] 
            if self.fixed_eval is not None:
                self.fixed_eval.validate_reset(i, info)
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        futures = []
        for worker in self.workers:
            future = worker.getobs.remote()
            futures.append(future)

        images = ray.get(futures)
        return images

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def close(self):
        """
        Close all workers
        """
        # Kill all Ray actors
        for worker in self.workers:
            ray.kill(worker)

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
    return AlfworldEnvs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)
