import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def compare_halide_interactions(interaction_files):
    """Compare the interactions per step of several halides.

    interaction_files maps a halide name to a csv file written by
    HalideInteractionAnalyzer.run_analysis(output_prefix=...). Draws a boxplot
    and a KDE, and returns the interactions as a table (halide, interactions).

    The counts are totals, so only compare systems with the same number of N
    atoms and halide ions, each with a cutoff that suits its halide.
    """
    tables = []
    for halide, csv_file in interaction_files.items():
        table = pd.read_csv(csv_file)
        if 'interactions' not in table.columns:
            raise ValueError(f"{csv_file} has no 'interactions' column")
        tables.append(pd.DataFrame({'halide': halide, 'interactions': table['interactions']}))
    data = pd.concat(tables, ignore_index=True)

    fig, (ax_box, ax_kde) = plt.subplots(1, 2, figsize=(14, 6))
    sns.boxplot(data=data, x='halide', y='interactions', hue='halide', ax=ax_box)
    ax_box.set_xlabel('Halide')
    ax_box.set_ylabel('Interactions per Step')

    # Each curve has area 1, so trajectories of different length can be compared
    sns.kdeplot(data=data, x='interactions', hue='halide', common_norm=False, cut=0, fill=True, alpha=0.3, ax=ax_kde)
    ax_kde.set_xlabel('Interactions per Step')
    ax_kde.set_ylabel('Probability Density')

    fig.suptitle('Halide Interaction Comparison')
    fig.tight_layout()
    plt.show()
    return data
