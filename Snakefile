# Snakefile — executive backend ONLY. Rules import a function from src/income/
# and wire inputs -> outputs; all logic lives in income.pipeline / income.*.
#
# Fast reproduce (~15 min GPU):  snakemake -n   then   snakemake --cores 8
#     parse -> features -> arm_test + submit  ->  submissions/cascade_v4.csv
# Research validation (optional, ~35 min):     snakemake validate --cores 8
#     5-fold OOF for the blend arm and the champion block (plain + shifted WMAE).

configfile: "configs/default.yaml"

from income import pipeline

rule all:
    input:
        "submissions/cascade_v4.csv",

rule validate:
    input:
        "oof/labelshift2_oof.npy",
        "oof/final_v4_oof.npy",

rule parse:
    output:
        "data/processed/train.parquet",
        "data/processed/test.parquet",
    run:
        pipeline.parse()

rule features:
    input:
        "data/processed/train.parquet",
        "data/processed/test.parquet",
    output:
        "data/processed/train_feat.parquet",
        "data/processed/test_feat.parquet",
    run:
        pipeline.features_stage()

rule folds:
    input:
        "data/processed/train_feat.parquet",
    output:
        "oof/folds.json",
    run:
        pipeline.folds()

rule arm_test:
    input:
        "data/processed/train_feat.parquet",
        "data/processed/test_feat.parquet",
    output:
        "oof/labelshift2_test.npy",
    run:
        pipeline.arm_test()

rule submit:
    input:
        "data/processed/train_feat.parquet",
        "data/processed/test_feat.parquet",
        "oof/labelshift2_test.npy",
    output:
        "submissions/cascade_v4.csv",
        "oof/final_v4_test.npy",
    run:
        pipeline.submit()

rule validate_arm:
    input:
        "data/processed/train_feat.parquet",
        "oof/folds.json",
    output:
        "oof/labelshift2_oof.npy",
    run:
        pipeline.validate_arm()

rule validate_champion:
    input:
        "data/processed/train_feat.parquet",
        "oof/folds.json",
        "oof/labelshift2_oof.npy",   # blend readout needs the arm OOF
    output:
        "oof/final_v4_oof.npy",
    run:
        pipeline.validate_champion()
