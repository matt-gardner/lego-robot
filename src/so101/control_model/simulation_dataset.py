from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from so101.control_model.command import (
    ROLE_PROMPTS,
    TASK_PROMPTS,
    camera_point_from_projection,
    task_phase_prompt,
)
from so101.collection_sources import collection_sources
from so101.simulation_corpus import load_catalog, validate_clean_expert
from so101.episode_storage import EpisodeStorage
from so101.sft_view import HISTORY, HORIZON, KIND, SftView, is_sft_view
from so101.trajectory_data import encode_actions
from .view_rows import RowReader, Rows, loaded, view_table


class EntityTrajectoryDataset(Dataset):
    def __init__(
        self,
        collection: Path,
        horizon: int,
        history_steps: int,
        max_entities: int = 4,
        tasks: tuple[str, ...] | None = None,
        normalization: dict[str, list[float]] | None = None,
        phase_prompts: bool = False,
        excluded_sources: tuple[str, ...] = (),
        storage_path: Path | None = None,
        wrist_rgb_provider=None,
        current_rgb_only=False,
        box_sights=False,
        seen_command=None,
    ):
        if horizon <= 0 or history_steps <= 0:
            raise ValueError("horizon and history_steps must be positive")
        self.view = SftView(collection) if is_sft_view(collection) else None
        report = self.view.report if self.view is not None else load_catalog(collection)
        self.wrist_rgb_provider = wrist_rgb_provider
        self.dense_live = self.view is not None
        if self.dense_live and (wrist_rgb_provider is None or storage_path is not None or not current_rgb_only):
            raise ValueError('SFT view samples require a live wrist provider and one current image, not stored images')
        self.box_sights = box_sights  # Commands as ``live_amodal.sight`` instead of boxes in the image plane.
        self.seen_command = seen_command  # ``seen_command.Errors``: the policy is told a direction and a box in the picture, with these errors.
        if seen_command is not None and (box_sights or not self.dense_live):
            raise ValueError('seen_command takes the place of box_sights and needs an SFT view')
        if box_sights and not self.dense_live:
            raise ValueError('Only an SFT view has the geometry for box_sights')
        if not self.dense_live and report.get('kind') == KIND:
            raise ValueError('Dense recordings load only through an SFT view')
        self.storage = EpisodeStorage(storage_path) if storage_path is not None else None
        if self.storage is not None and self.storage.catalog != report:
            self.storage.close()
            raise ValueError("Episode storage catalog differs from requested collection")
        self.horizon = horizon
        self.history_steps = history_steps
        self.current_rgb_only = current_rgb_only
        self.max_entities = max_entities
        self.phase_prompts = phase_prompts
        self.episodes = []
        self.samples = []
        self.first_frames = []  # Of an SFT view: each sample's source frame, known without its rows.
        table = view_table(self.view)['segments'] if self.dense_live else None
        reader = RowReader(self.view) if self.dense_live else None
        self.episode_sample_indices: list[list[int]] = []
        self.episode_focus_sample_indices: list[list[int]] = []
        self.task_episode_indices: dict[str, list[int]] = {}
        self.obstacle_episode_indices: list[int] = []
        pair_groups: dict[tuple, list[int]] = {}
        task_contrast_groups: dict[tuple, list[int]] = {}
        states, actions = [], []
        excluded = {Path(source).resolve() for source in excluded_sources}
        # Packed storage keys episodes by the catalog's recorded source strings.
        self._storage_keys = {}
        for source_index, (source_key, source_name) in enumerate(zip(
            report["successful_episodes"], collection_sources(collection, report),
        )):
            source = Path(source_name)
            self._storage_keys[source] = Path(source_key)
            if source.resolve() in excluded:
                continue
            if self.dense_live:
                known = table[source_key]
                episode, rows = known['episode'], Rows(reader, source_key, known['length'])
            else:
                episode = json.loads(self.read_bytes(source, "episode.json"))
                rows = None
            if "scene_version" in report and episode["initial"].get("scene_version") != report["scene_version"]:
                raise ValueError(f"{source}: mixed physics versions in entity collection")
            if tasks is not None and episode["task"] not in tasks:
                continue
            if rows is None:
                rows = [json.loads(line) for line in self.read_bytes(source, "frames.jsonl").splitlines()]
            if not self.dense_live:  # Of a view this was checked for its table.
                validate_clean_expert(episode, rows)
            if "initial_history_action" in episode:
                initial_action = np.asarray(episode["initial_history_action"], dtype=np.float32)
                if initial_action.shape != (6,) or not np.isfinite(initial_action).all():
                    raise ValueError(f"{source}: invalid initial action-history state")
            if not rows or (not self.dense_live and any(
                key not in row
                for row in rows
                for key in (
                    "command_boxes",
                    "command_visibility",
                    "command_depth_m",
                    "command_depth_valid",
                    "command_roles",
                )
            )):
                raise ValueError(f"{source}: missing entity trajectory labels")
            entity_count = known['entities'] if self.dense_live else len(rows[0]["command_roles"])
            if not 0 < entity_count <= max_entities or (not self.dense_live and any(
                len(row[key]) != entity_count
                for row in rows
                for key in (
                    "command_boxes",
                    "command_visibility",
                    "command_depth_m",
                    "command_depth_valid",
                    "command_roles",
                )
            )):
                raise ValueError(f"{source}: inconsistent command entities")
            if self.dense_live:
                if (history_steps, horizon) != (HISTORY, HORIZON):raise ValueError('SFT view windows have fixed history and horizon')
                indices=report['segments'][source_key]['offsets']
                if not indices:continue
                self.first_frames.extend(known['frames'])
            else: indices=range(len(rows))
            episode_index = len(self.episodes)
            self.episodes.append((source, episode, rows))
            self.task_episode_indices.setdefault(episode["task"], []).append(
                episode_index
            )
            if episode.get("obstacles"):
                self.obstacle_episode_indices.append(episode_index)
            first_sample = len(self.samples)
            self.samples.extend((episode_index, index) for index in indices)
            self.episode_sample_indices.append(
                list(range(first_sample, len(self.samples)))
            )
            focus_phases = {
                "push": {"push_lower", "push", "push_realign"},
                "place": {
                    "lift",
                    "place_carry",
                    "place_lower",
                    "place_release",
                },
            }.get(episode["task"], set())
            if episode.get("obstacles"):
                focus_phases = {
                    "avoid_obstacle_1",
                    "avoid_obstacle_2",
                    "approach",
                    "descend",
                }
            self.episode_focus_sample_indices.append([first_sample + n for n in known['focus']] if self.dense_live else [
                first_sample + index
                for index, frame in enumerate(indices)
                if rows[frame].get("phase") in focus_phases
            ])
            scene_seed = episode.get(
                "scene_seed", episode.get("initial", {}).get("seed")
            )
            pair_id = (
                ("explicit", str(episode["pair_id"]))
                if "pair_id" in episode
                else ("adjacent", str(source.parent), source_index // 2,
                      episode["task"], scene_seed)
            )
            pair_groups.setdefault(pair_id, []).append(episode_index)
            if scene_seed is not None:
                if episode["task"] in ("grasp", "view"):
                    contrast_key = (
                        "unary",
                        scene_seed,
                        episode.get("target"),
                    )
                else:
                    contrast_key = (
                        "binary",
                        scene_seed,
                        episode.get("target"),
                        episode.get("destination"),
                    )
                task_contrast_groups.setdefault(contrast_key, []).append(
                    episode_index
                )
            if normalization is None:
                states.extend(row["state"] for row in loaded(rows))
                actions.extend(row["action"] for row in loaded(rows))
        if not self.samples:
            raise ValueError("Collection contains no samples")
        self.pair_groups_by_task: dict[str, list[list[int]]] = {}
        for indices in pair_groups.values():
            if len(indices) < 2:
                continue
            task = self.episodes[indices[0]][1]["task"]
            if any(self.episodes[index][1]["task"] != task for index in indices):
                raise ValueError("Paired command group mixes task phrases")
            self.pair_groups_by_task.setdefault(task, []).append(indices)
        self.pair_groups = [
            group
            for groups in self.pair_groups_by_task.values()
            for group in groups
        ]
        if not self.pair_groups and report.get("kind") != "grasp-window-sft-v1" and not self.dense_live:
            raise ValueError("Entity collection must contain paired command episodes")
        self.task_contrast_groups = [
            indices
            for indices in task_contrast_groups.values()
            if len({self.episodes[index][1]["task"] for index in indices}) >= 2
        ]
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if normalization is None:
            self.state_mean = states.mean(axis=0)
            self.state_std = np.maximum(
                states.std(axis=0), np.ones(6, dtype=np.float32)
            )
            self.action_mean = actions.mean(axis=0)
            self.action_std = np.maximum(
                actions.std(axis=0), np.ones(6, dtype=np.float32)
            )
        else:
            self.state_mean = np.asarray(
                normalization["state_mean"], dtype=np.float32
            )
            self.state_std = np.asarray(
                normalization["state_std"], dtype=np.float32
            )
            self.action_mean = np.asarray(
                normalization["action_mean"], dtype=np.float32
            )
            self.action_std = np.asarray(
                normalization["action_std"], dtype=np.float32
            )
            if any(
                value.shape != (6,)
                for value in (
                    self.state_mean,
                    self.state_std,
                    self.action_mean,
                    self.action_std,
                )
            ) or np.any(self.state_std <= 0) or np.any(self.action_std <= 0):
                raise ValueError("Invalid normalization override")
        self.offset_std = None if normalization is None or 'offset_std' not in normalization else np.asarray(normalization['offset_std'], np.float32)
        if self.offset_std is not None and (not self.dense_live or self.offset_std.shape != (horizon, 6) or not (self.offset_std > 0).all()):
            raise ValueError('Offset targets need an SFT view and a positive spread for every step and joint')

    def __len__(self) -> int:
        return len(self.samples)

    def read_bytes(self, source: Path, relative: str) -> bytes:
        if self.storage is not None:
            return self.storage.read(self._storage_keys.get(source, source), relative)
        return (source / relative).read_bytes()

    def _image(self, source: Path, row: dict) -> torch.Tensor:
        if self.wrist_rgb_provider is not None:
            # This hook replaces pixel transport only. History, entities, action
            # targets and future tracking labels still use production assembly.
            rgb = self.wrist_rgb_provider(source, row)
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (240, 320, 3):
                raise ValueError("Live wrist observation must be a single 320x240 uint8 RGB frame")
            image=torch.from_numpy(rgb.copy()).permute(2, 0, 1)
            if getattr(self.wrist_rgb_provider,'queue_uint8',False):return image
            return image.float() / 255
        if self.storage is None:
            bgr = cv2.imread(str(source / row["image"]))
        else:
            bgr = cv2.imdecode(
                np.frombuffer(self.read_bytes(source, row["image"]), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
        if bgr is None:
            raise RuntimeError(f"Missing image {source / row['image']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        episode_index, index = self.samples[item]
        source, episode, rows = self.episodes[episode_index]
        rows = loaded(rows)
        history_indices = np.arange(index - self.history_steps + 1, index + 1).clip(0)
        future_indices = np.arange(index, index + self.horizon).clip(max=len(rows) - 1)
        box_indices = np.arange(index + 1, index + self.horizon + 1).clip(max=len(rows) - 1)
        future_pad = np.arange(index, index + self.horizon) >= len(rows)
        if self.dense_live:
            if future_pad.any() or history_indices[0]<0 or box_indices[-1] != index+self.horizon: raise ValueError('Dense window reached a discontinuity')
            self.wrist_rgb_provider.prepare(source,episode,rows,index,box_indices[-1])
        history_images = torch.stack([self._image(source, rows[i]) for i in ([index] if self.current_rgb_only else history_indices)])
        history_state = np.asarray([rows[i]["state"] for i in history_indices], dtype=np.float32)
        prior_indices = np.maximum(history_indices - 1, 0)
        history_action = np.asarray([rows[i]["action"] for i in prior_indices], dtype=np.float32)
        if self.dense_live:
            history_action=np.asarray([rows[i]['previous_applied'] for i in history_indices],dtype=np.float32)
        elif "initial_history_action" in episode:
            history_action[history_indices == 0] = episode["initial_history_action"]
        future_actions = np.asarray([rows[i]["action"] for i in future_indices], dtype=np.float32)
        entity_count = len(rows[index]["command_roles"])
        # A concurrent train-only producer must not reseed the process-wide validation RNG.
        entity_order = getattr(self.wrist_rgb_provider,'role_rng',np.random).permutation(entity_count)

        def pad(values: np.ndarray, fill: float = 0) -> np.ndarray:
            shape = (*values.shape[:-2], self.max_entities, values.shape[-1])
            padded = np.full(shape, fill, dtype=np.float32)
            padded[..., :entity_count, :] = values
            return padded

        boxes_key = 'amodal_sights' if self.box_sights else 'amodal_features' if self.dense_live else 'command_boxes'
        future_boxes = pad(np.asarray([
            np.column_stack((
                rows[i][boxes_key],
                rows[i]["command_visibility"],
            ))[entity_order]
            for i in box_indices
        ], dtype=np.float32))
        future_depth = np.zeros(
            (self.horizon, self.max_entities), dtype=np.float32
        )
        future_depth[:, :entity_count] = np.asarray(
            [
                np.asarray(rows[i]["command_depth_m"])[entity_order]
                for i in box_indices
            ],
            dtype=np.float32,
        )
        future_depth_valid = np.zeros(
            (self.horizon, self.max_entities), dtype=np.float32
        )
        future_depth_valid[:, :entity_count] = np.asarray(
            [
                np.asarray(rows[i]["command_depth_valid"])[entity_order]
                for i in box_indices
            ],
            dtype=np.float32,
        )
        future_center_valid = np.zeros(
            (self.horizon, self.max_entities), dtype=np.float32
        )
        future_center_valid[:, :entity_count] = np.asarray(
            [
                np.asarray(rows[i].get(
                    "command_center_valid",
                    rows[i]["command_visibility"],
                ))[entity_order]
                for i in box_indices
            ],
            dtype=np.float32,
        )
        geometry=rows[index][boxes_key];visibility=rows[index]['command_visibility']
        current_box = np.zeros((self.max_entities, len(geometry[0])), dtype=np.float32)
        if self.box_sights:
            future_center_valid[:,:entity_count]=1  # A direction and size exist everywhere.
        elif self.dense_live:
            future_center_valid[:,:entity_count]=np.asarray([np.asarray(rows[i]['amodal_valid'])[entity_order] for i in box_indices],dtype=np.float32)
        current_box[:entity_count]=np.asarray(geometry,dtype=np.float32)[entity_order]
        current_visibility=np.zeros(self.max_entities,dtype=np.float32)
        current_visibility[:entity_count]=np.asarray(visibility,dtype=np.float32)[entity_order]
        current_depth = np.zeros(self.max_entities, dtype=np.float32)
        current_depth[:entity_count] = np.asarray(
            rows[index]["command_depth_m"], dtype=np.float32
        )[entity_order]
        current_depth_valid = np.zeros(self.max_entities, dtype=np.float32)
        current_depth_valid[:entity_count] = np.asarray(
            rows[index]["command_depth_valid"], dtype=np.float32
        )[entity_order]
        seen = getattr(self, 'seen_command', None) is not None
        if seen:
            told, later, known = (np.asarray(rows[index][name], dtype=np.float32) for name in ('seen_now', 'seen_future', 'seen_known'))
            current_box = np.zeros((self.max_entities, told.shape[-1]), dtype=np.float32)
            current_box[:entity_count] = told[entity_order]
            future_boxes = np.concatenate([pad(later[:, entity_order]), future_boxes[..., -1:]], -1)
            future_known = pad(known[:, entity_order, None])[..., 0]
            future_center_valid[:, :entity_count] = 1
            current_visibility.fill(0)  # Whether something covers the piece is not told; no box is.
        if self.dense_live:
            # Current optical depth is not a public measured input in these tapes. Future optical depths are labels only.
            current_depth.fill(0); current_depth_valid.fill(0)
        current_camera_position = np.zeros(
            (self.max_entities, 3), dtype=np.float32
        )
        for entity_index in range(entity_count):
            if current_depth_valid[entity_index] > .5:
                current_camera_position[entity_index] = (
                    camera_point_from_projection(
                        float(current_box[entity_index, 0]),
                        float(current_box[entity_index, 1]),
                        float(current_depth[entity_index]),
                    )
                )
        roles = [
            ROLE_PROMPTS[rows[index]["command_roles"][entity_index]]
            for entity_index in entity_order
        ] + [ROLE_PROMPTS["object"]] * (self.max_entities - entity_count)
        return {
            "images": history_images,
            "history_state": torch.from_numpy(
                (history_state - self.state_mean) / self.state_std
            ),
            "history_action": torch.from_numpy(
                (history_action - self.action_mean) / self.action_std
            ),
            "actions": torch.from_numpy(
                encode_actions(future_actions, history_action[-1], self.normalization())
            ),
            "action_is_pad": torch.from_numpy(future_pad),
            "entity_box": torch.from_numpy(current_box),
            **({'entity_box_valid':torch.from_numpy(current_box[:,2]>0)} if self.dense_live else {}),
            "entity_visibility": torch.from_numpy(current_visibility),
            "entity_depth_m": torch.from_numpy(current_depth),
            "entity_depth_valid": torch.from_numpy(current_depth_valid),
            "entity_camera_position": torch.from_numpy(
                current_camera_position
            ),
            "entity_mask": torch.arange(self.max_entities) < entity_count,
            "future_box": torch.from_numpy(future_boxes[..., :-1]),
            "future_visibility": torch.from_numpy(future_boxes[..., -1]),
            **({'future_box_known': torch.from_numpy(future_known)} if seen else {}),
            "future_depth_m": torch.from_numpy(future_depth),
            "future_depth_valid": torch.from_numpy(future_depth_valid),
            "future_center_valid": torch.from_numpy(future_center_valid),
            **({'future_shape_valid':torch.from_numpy(future_center_valid.copy())} if self.dense_live else {}),
            "task": (
                task_phase_prompt(episode["task"], rows[index].get("phase", ""))
                if self.phase_prompts
                else TASK_PROMPTS.get(episode["task"], episode["task"])
            ),
            "roles": roles,
        }

    def normalization(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            **({"offset_std": self.offset_std.tolist()} if self.offset_std is not None else {}),
        }

    def _sample_pool(
        self,
        rng: np.random.Generator,
        episode: int,
        focus_probability: float,
    ) -> list[int]:
        focused = self.episode_focus_sample_indices[episode]
        if focused and rng.random() < focus_probability:
            return focused
        return self.episode_sample_indices[episode]

    def paired_indices(
        self,
        rng: np.random.Generator,
        batch_size: int,
        focus_probability: float = 0.,
    ) -> list[int]:
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("Paired batches require a positive even batch size")
        if not self.pair_groups:
            raise ValueError("Window collection has no paired commands; use unpaired sampling")
        indices = []
        tasks = tuple(self.pair_groups_by_task)
        for _ in range(batch_size // 2):
            task = tasks[int(rng.integers(len(tasks)))]
            groups = self.pair_groups_by_task[task]
            group = groups[int(rng.integers(len(groups)))]
            selected = rng.choice(group, size=2, replace=False)
            first = self._sample_pool(
                rng, int(selected[0]), focus_probability
            )
            second = self._sample_pool(
                rng, int(selected[1]), focus_probability
            )
            frame = int(rng.integers(min(len(first), len(second))))
            indices.extend((first[frame], second[frame]))
        return indices

    def balanced_indices(
        self,
        rng: np.random.Generator,
        batch_size: int,
        focus_probability: float = 0.,
    ) -> list[int]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        tasks = tuple(self.task_episode_indices)
        indices = []
        for _ in range(batch_size):
            task = tasks[int(rng.integers(len(tasks)))]
            episodes = self.task_episode_indices[task]
            episode = episodes[int(rng.integers(len(episodes)))]
            samples = self._sample_pool(rng, episode, focus_probability)
            indices.append(samples[int(rng.integers(len(samples)))])
        return indices

    def obstacle_balanced_indices(
        self,
        rng: np.random.Generator,
        batch_size: int,
        obstacle_probability: float,
        focus_probability: float = 0.,
    ) -> list[int]:
        if (
            batch_size <= 0
            or not 0 <= obstacle_probability <= 1
        ):
            raise ValueError(
                "batch_size must be positive and obstacle_probability "
                "must be within [0, 1]"
            )
        tasks = tuple(self.task_episode_indices)
        indices = []
        for _ in range(batch_size):
            if (
                self.obstacle_episode_indices
                and rng.random() < obstacle_probability
            ):
                episodes = self.obstacle_episode_indices
            else:
                task = tasks[int(rng.integers(len(tasks)))]
                episodes = self.task_episode_indices[task]
            episode = episodes[int(rng.integers(len(episodes)))]
            samples = self._sample_pool(
                rng, episode, focus_probability
            )
            indices.append(samples[int(rng.integers(len(samples)))])
        return indices

    def task_contrast_indices(
        self,
        rng: np.random.Generator,
        batch_size: int,
        focus_probability: float = 0.,
    ) -> list[int]:
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("Task-contrast batches require a positive even batch size")
        if not self.task_contrast_groups:
            raise ValueError("Collection contains no cross-task matched scenes")
        indices = []
        for _ in range(batch_size // 2):
            group = self.task_contrast_groups[
                int(rng.integers(len(self.task_contrast_groups)))
            ]
            first = int(rng.integers(len(group)))
            alternatives = [
                index
                for index in range(len(group))
                if self.episodes[group[index]][1]["task"]
                != self.episodes[group[first]][1]["task"]
            ]
            second = alternatives[int(rng.integers(len(alternatives)))]
            first_samples = self._sample_pool(
                rng, group[first], focus_probability
            )
            second_samples = self._sample_pool(
                rng, group[second], focus_probability
            )
            frame = int(rng.integers(min(len(first_samples), len(second_samples))))
            indices.extend((first_samples[frame], second_samples[frame]))
        return indices
