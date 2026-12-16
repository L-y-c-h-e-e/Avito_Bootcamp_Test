import hydra
from omegaconf import DictConfig
from src.data.manifest import ensure_events, ensure_targets, ensure_features

@hydra.main(
    version_base="1.3",
    config_path="../../configs/data_prepare",
    config_name="prepare",
)
def main(cfg: DictConfig) -> None:
    if cfg.stage == 'build_events':
        ensure_events(cfg)

    elif cfg.stage == 'build_targets':
        ensure_targets(cfg)

    elif cfg.stage == 'build_full':
        ensure_features(cfg)
        ensure_events(cfg)
        ensure_targets(cfg)

    elif cfg.stage == 'build_features':
        ensure_features(cfg)

    else:
        raise ValueError(f"Неизвестный stage: {cfg.stage}")


if __name__ == '__main__':
    main()
