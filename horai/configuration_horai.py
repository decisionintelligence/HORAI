from transformers import PretrainedConfig


class HORAIConfig(PretrainedConfig):
    model_type = "horai"

    @classmethod
    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        config_dict, kwargs = super().get_config_dict(pretrained_model_name_or_path, **kwargs)
        if config_dict.get("model_type") == "gents":
            config_dict = {**config_dict, "model_type": cls.model_type}
        return config_dict, kwargs

    def __init__(
            self,
            token_len: int = 48, ##Patch len
            hidden_size: int = 512,
            intermediate_size: int = 1024,
            num_enc_layers: int = 12,
            num_dec_layers: int = 12,
            num_attention_heads: int = 8,
            hidden_act: str = "silu",
            rope_theta: int = 10000,
            dropout_rate: float = 0.2,
            max_position_embeddings: int = 10000,
            threshold_ratio: list[float] = [0.2, 0.3, 0.4, 0.5],
            mask_ratio: float = 0.5,
            cal_forecast_loss: bool = False,
            llm_hidden_size: int = 896,
            vit_hidden_size: int = 1024,
            use_vision_lora: bool = True,
            use_language_lora: bool = True,
            select_vision_layer: int = -1,
            select_laguage_layer: int = -1,
            internvl_vision_dir: str = "",
            **kwargs,
    ):
        self.token_len = token_len
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_enc_layers = num_enc_layers
        self.num_dec_layers = num_dec_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.rope_theta = rope_theta
        self.dropout_rate = dropout_rate
        self.max_position_embeddings = max_position_embeddings
        self.threshold_ratio = threshold_ratio
        self.mask_ratio = mask_ratio
        self.cal_forecast_loss = cal_forecast_loss
        self.llm_hidden_size = llm_hidden_size
        self.vit_hidden_size = vit_hidden_size
        self.use_vision_lora = use_vision_lora
        self.use_language_lora = use_language_lora
        self.select_vision_layer = select_vision_layer
        self.select_language_layer = select_laguage_layer
        self.internvl_vision_dir = internvl_vision_dir

        super().__init__(
            **kwargs,
        )


HORAIConfig.register_for_auto_class("AutoConfig")
