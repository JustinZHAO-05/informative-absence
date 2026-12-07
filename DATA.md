# Data sources

| Study | Source and pinned input |
| --- | --- |
| Samara et al., artificial-language learning | [OSF project](https://osf.io/4jdvf/), `OSF_Submission1.zip` ([file](https://osf.io/download/97w5u/)) |
| Ambridge et al., causative judgments | [OSF project](https://osf.io/7f2dg/), `AAA_CLASS_R_Analyses.zip` ([file](https://osf.io/download/3dqgw/)) |
| UD-English-CHILDES | [Three gold CoNLL-U partitions at the pinned commit](https://github.com/UniversalDependencies/UD_English-CHILDES/tree/e37d8fafcf99dbb58e49316977790c820b6b50e0), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Ordin et al., recognition choices | [Figshare recognition archive](https://doi.org/10.6084/m9.figshare.9988610.v1), `ERP_Test.zip`, file ID `18017720` |

Hashes and sizes are in [inputs.json](inputs.json). The [recognition test paper](https://doi.org/10.1111/ejn.14657) identifies the Figshare archives for the recognition and familiarization phases. `EEG_Exposure.zip` ([DOI](https://doi.org/10.6084/m9.figshare.9989000.v1)) is the familiarization archive.

## Ordin recognition analysis

The source member is `ERP_Test/export/OldFiles/CAREFULWITHLABELS!_550-650_MeanVoltage_WvsPHvsNW_withBehav.sav`. Its behavioral columns `W_PH`, `W_NW`, and `PH_NW` give the preferred-choice counts for each contrast. We matched all 84 participant-by-contrast counts in the paper's archived choice table to these columns. The cohort is the 28 participants in the archived analysis, with 24 choices per contrast per participant, for 2,016 choices. The source table also contains two participants outside this analysis cohort and blank rows. The analysis script applies that same cohort and reproduces the three means and the 20,000-draw participant-bootstrap intervals. The archived trial-level table and the original SPSS and EEG files remain at their respective sources.

## Files in this repository

The results folder contains selected aggregate outcomes and synthetic simulation outputs. The workflow generates participant-level and corpus-level working files locally. Original datasets retain their source terms. The open-source license covers the research scripts. The finished manuscript figures incorporate credited [Storyset artwork](https://storyset.com/illustration/coffee-shop/pana) in Figures 2–6 under the [Storyset terms](https://storyset.com/terms).
