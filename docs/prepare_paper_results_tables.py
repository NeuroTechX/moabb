from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


pipelines_files = {
    "SSVEP_CCA": "CCA-SSVEP.yml",
    "SSVEP_MsetCCA": "MsetCCA-SSVEP.yml",
    "SSVEP_MDM": "MDM-SSVEP.yml",
    "SSVEP_TS+LR": "TSLR-SSVEP.yml",
    "SSVEP_TS+SVM": "TSSVM_grid.yml",
    "SSVEP_TRCA": "TRCA-SSVEP.yml",
    "itCCA-SSVEP": "itCCA-SSVEP.yml",
    "eCCA-SSVEP": "eCCA-SSVEP.yml",
    "TRCA-R-SSVEP": "TRCA_R-SSVEP.yml",
    "SSCOR-SSVEP": "SSCOR-SSVEP.yml",
    "TDCA-SSVEP": "TDCA-SSVEP.yml",
    "MsetCCA-SSVEP": "MsetCCA-SSVEP.yml",
    "SSVEP CCA": "CCA-SSVEP.yml",
    "XDAWN+LDA": "xDAWN_LDA.yml",
    "XDAWNCov+MDM": "XdawnCov_MDM.yml",
    "XDAWNCov+TS+SVM": "XdawnCov_TS_SVM.yml",
    "ERPCov+MDM": "ERPCov_MDM.yml",
    "ERPCov(svd_n=4)+MDM": "ERPCov_MDM.yml",
    "ACM+TS+SVM": "AUG_TANG_SVM_grid.yml",
    "CSP+LDA": "CSP.yml",
    "CSP+SVM": "CSP_SVM_grid.yml",
    "DLCSPauto+shLDA": "regCSP%2BshLDA.yml",
    "DeepConvNet": "Keras_DeepConvNet.yml",
    "EEGITNet": "Keras_EEGITNet.yml",
    "EEGNeX": "Keras_EEGNeX.yml",
    "EEGNet_8_2": "Keras_EEGNet_8_2.yml",
    "EEGTCNet": "Keras_EEGITNet.yml",
    "FilterBank+SVM": "FBCSP.py",
    "FgMDM": "FgMDM.yml",
    "LogVariance+LDA": "LogVar.yml",
    "LogVariance+SVM": "LogVar_grid.yml",
    "MDM": "MDM.yml",
    "ShallowConvNet": "Keras_ShallowConvNet.yml",
    "TRCSP+LDA": "WTRCSP.py",
    "TS+EL": "EN_grid.yml",
    "TS+LR": "TSLR.yml",
    "TS+SVM": "TSSVM_grid.yml",
}


def wrap_pipeline(name: str) -> str:
    name = name.split("`")[1]
    file_name = pipelines_files.get(name)
    if file_name is not None:
        # Required due to Keras removal from MOABB; prevents broken links.
        branch = "develop" if "Keras" not in file_name else "v1.1.2"
        url = f"https://github.com/NeuroTechX/moabb/blob/{branch}/pipelines/{file_name}"
        return f'<a href="{url}">{name}</a>'
    return name


def wrap_dataset(name: str) -> str:
    if name == "Pipeline":
        return name

    name = name.split("`")[1]
    url = f'<a class="reference internal" href="generated/moabb.datasets.{name}.html#moabb.datasets.{name}" title="moabb.datasets.{name}"><code class="xref py py-class docutils literal notranslate"><span class="pre">{name}</span></code></a>'
    return url


def add_overall_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the Average and the Mean rank of each pipeline over the datasets.

    A cell reads ``mean±std`` and only its mean is used. The Average is the plain
    mean of these dataset means, so each dataset counts once whatever its number
    of subjects, as in the tables of the paper. It is computed from the two
    decimals shown, so it can differ by 0.01 from the Average printed in the
    paper. The Mean rank is the rank of the pipeline within each dataset (1 is
    the best, ties share their rank) averaged over the datasets. A pipeline that
    lacks a score on a dataset is not comparable with the others: it is left out
    of the ranking and gets neither.
    """
    scores = df.drop(columns="Pipeline").apply(
        lambda column: pd.to_numeric(
            column.astype(str).str.split("±").str[0], errors="coerce"
        )
    )
    complete = scores.dropna()
    # Averaging in hundredths, which are exact, rounds a mean such as 80.405 up
    # to 80.41 whatever the float error.
    hundredths = (complete * 100).round()
    overall = {
        "Average": (hundredths.mean(axis=1) + 0.5) // 1 / 100,
        "Mean rank": complete.rank(ascending=False).mean(axis=1),
    }
    for position, (name, values) in enumerate(overall.items(), start=1):
        formatted = values.map("{:.2f}".format).reindex(df.index, fill_value="")
        df.insert(position, name, formatted)
    return df


def main(source_dir: str, target_dir: str) -> None:
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    for file in Path(source_dir).glob("*.csv"):
        target_file = target_path / file.name
        print(f"Processing {file} -> {target_file}")
        df = pd.read_csv(file, index_col=False, header=0, skipinitialspace=True)
        df.columns = df.columns.map(wrap_dataset)
        df["Pipeline"] = df["Pipeline"].apply(wrap_pipeline)
        df = add_overall_columns(df)
        html_table = df.to_html(
            index=False,
            classes=["moabb-table", "sortable", "hover", "row-border", "order-column"],
            escape=False,
            table_id=file.stem,
        )
        with open(f"{target_path}/{file.stem}.html", "w", encoding="utf-8") as f:
            f.write(html_table)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source_dir", type=str)
    parser.add_argument("target_dir", type=str)
    args = parser.parse_args()
    main(args.source_dir, args.target_dir)
    print(args.target_dir)
