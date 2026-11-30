# Dataset Documentation: Concrete Compressive Strength

## 1. Data Source & Provenance
- **Dataset Name:** Concrete Compressive Strength
- **Repository:** UCI Machine Learning Repository (Dataset ID: 165)
- **Official Link:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Problem Type:** Tabular Regression
- **Instances:** 1,030 samples | **Features:** 8 quantitative inputs + 1 target variable

## 2. Data Dictionary
| Column Name | Role | Unit | Description |
| :--- | :--- | :--- | :--- |
| `cement` | Feature | kg/m³ | Quantity of cement in the mixture |
| `blast_furnace_slag` | Feature | kg/m³ | Quantity of blast furnace slag |
| `fly_ash` | Feature | kg/m³ | Quantity of fly ash |
| `water` | Feature | kg/m³ | Quantity of water |
| `superplasticizer` | Feature | kg/m³ | Quantity of superplasticizer |
| `coarse_aggregate` | Feature | kg/m³ | Quantity of coarse aggregate |
| `fine_aggregate` | Feature | kg/m³ | Quantity of fine aggregate |
| `age` | Feature | Days (1–365) | Curing time of the concrete |
| `compressive_strength` | **Target** | MPa | Concrete compressive strength |

## 3. How to Load & Verify Data (For Team Members)
1. Run the ingestion script from the project root:
   ```bash
   python src/data_loader.py
   ```