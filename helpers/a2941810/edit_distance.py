"""Puts the told distance into the model file (modeling_entity_smolvla.py), all or nothing. Run once."""
import os
from pathlib import Path

file = Path(os.environ['CODES']) / 'code-closing/src/so101/control_model/modeling_entity_smolvla.py'
text = file.read_text()
changes = [
    ('from so101.control_model.seen_command import SIZE as SEEN_SIZE\n', 'from so101.control_model.seen_command import SIZE as SEEN_SIZE\nfrom so101.control_model import told_distance\n'),
    ('    image_layers: int | None = None\n\n    def __post_init__(self) -> None:\n', '''    image_layers: int | None = None
    # About how far the piece lies from the goal along the table, worked out from the told directions and the joints, see
    # ``told_distance``: None for a model without it, else the constants of its arm and normalization.
    told_distance: dict | None = None

    def __post_init__(self) -> None:
        if self.told_distance is not None:
            if not self.seen_command:
                raise ValueError("The told distance is worked out from seen_command")
            told_distance.check(self.told_distance)
'''),
    ("            self.no_box = nn.Embedding(1, text_hidden)  # Last for the same reason. It stands where the box's numbers would.\n", '''            self.no_box = nn.Embedding(1, text_hidden)  # Last for the same reason. It stands where the box's numbers would.
        if entity_config.told_distance is not None:
            self._init_told_distance()

    def _init_told_distance(self) -> None:
        # Starts at zero, so that the model with it is the model without it until it is trained.
        self.told_distance_proj = nn.Linear(told_distance.SIZE, self.entity_norm.weight.numel(), bias=False)
        nn.init.zeros_(self.told_distance_proj.weight)

    def open_told_distance(self, found: dict) -> EntityModelConfig:
        """Give a model without the told distance this input; returns its new settings."""
        if self.entity_config.told_distance is not None:
            raise ValueError("This model has the told distance already")
        self.entity_config = replace(self.entity_config, told_distance=found)
        self._init_told_distance()
        self.told_distance_proj.to(device=self.entity_norm.weight.device, dtype=self.entity_norm.weight.dtype)
        return self.entity_config
'''),
    ('''        camera_position: Tensor,
        entity_mask: Tensor,
    ) -> Tensor:
        roles = role_embeddings(self, role_tokens, role_attention_mask)
''', '''        camera_position: Tensor,
        entity_mask: Tensor,
        joints: Tensor | None = None,
    ) -> Tensor:
        roles = role_embeddings(self, role_tokens, role_attention_mask)
'''),
    ('''                told = layer(told)
            embeddings = self.entity_norm(roles + told)
''', '''                told = layer(told)
            if self.entity_config.told_distance is not None:
                found = self.entity_config.told_distance
                goal = told_distance.goal_rows(found, role_tokens, role_attention_mask, entity_mask)
                far = told_distance.shown(*told_distance.distance(found, boxes, joints, goal, entity_mask))
                extra = self.told_distance_proj(far.to(dtype=told.dtype))
                told = told + extra[:, None] * goal[..., None].to(dtype=told.dtype)
            embeddings = self.entity_norm(roles + told)
'''),
    ('''            camera_position,
            entity_mask,
        )
        history = torch.cat(''', '''            camera_position,
            entity_mask,
            history_state[:, -1],
        )
        history = torch.cat('''),
    ('''        config_data.pop("image_layers")
''', '''        config_data.pop("image_layers")
    if entity_config.told_distance is None:
        config_data.pop("told_distance")
'''),
    ('''    grasp_keys = {"model.current_grasp_head.weight"''', '''    if (entity_config.told_distance is not None) != ("model.told_distance_proj.weight" in source_state):
        raise ValueError("Settings and weights disagree about the told distance")
    grasp_keys = {"model.current_grasp_head.weight"'''),
]
for old, new in changes:
    assert text.count(old) == 1, (text.count(old), old)
    text = text.replace(old, new)
compile(text, str(file), 'exec')
part = file.with_suffix('.part')
part.write_text(text)
part.replace(file)
print('changed', file)
