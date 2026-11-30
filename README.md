# Lean Mass Fitness Analytics

## Project Objective
After excluding body-composition and body-size columns, how much of the variation
in lean body mass can be explained by demographics, workout habits, and nutrition?
The project follows a full data science workflow (cleaning, EDA, hypothesis tests,
Linear Regression and Random Forest models) and presents it in a Streamlit app
with AI-assisted decisions made through LangChain + Gemini.

## Dataset
Smart Fitness & Nutrition Analytics Dataset (20,000 rows, 54 columns)
https://huggingface.co/datasets/Idankhen/SmartFitnessNutritionAnalyticsDataset

## Key Findings
- `lean_mass_kg` equals Weight x (1 - Fat_Percentage/100) exactly, and Calories
  correlates 0.978 with Weight, so those columns were excluded as leakage.
- Workout frequency, experience level, and macronutrients show almost no linear
  relationship with lean mass (r squared under 0.1%).
- Random Forest reaches R2 = 0.88 on habit columns where Linear Regression gets
  0.005, so the pattern comes from combinations of columns. The exact mechanism
  was not identified, and the dataset appears to be synthetic.

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/BryanMartinez-Bautista/lean-mass-fitness-analytics.git
   cd lean-mass-fitness-analytics
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the dataset (saved to `data/fitness.csv`):
   ```bash
   python src/load_data.py
   ```
4. Clean the data (saved to `data/clean.csv`):
   ```bash
   python src/cleaning.py
   ```
5. Add your Gemini API key to a `.env` file (see `.env.example`). It is only
   needed for the AI assistant tab:
   ```
   GOOGLE_API_KEY=your_key_here
   ```
6. Run the app:
   ```bash
   python -m streamlit run src/app.py
   ```

The figures in `figures/` and the model results in `report/model_results.csv` are
included in the repository. To regenerate them, run `eda_heatmap.py`,
`eda_outliers.py`, `eda_groups.py`, and `models.py` from the project root.

## Project Structure
```
data/     - raw (fitness.csv) and cleaned (clean.csv) data
src/      - source code
            load_data.py, inspect_data.py, cleaning.py
            eda_heatmap.py, eda_outliers.py, eda_groups.py, eda_weight_check.py
            stats_tests.py, models.py, models_check.py, models_check2.py
            ai_assistant.py (LangChain + Gemini), ask_ai_data.py, app.py
figures/  - generated figures
report/   - AI interaction log, model results, figure notes, exported PDF
```

## AI Use
All data-preparation and analysis decisions were made through a LangChain + Gemini
workflow (`src/ai_assistant.py`). Each prompt, response, and my accepted, modified,
or rejected decision with justification is recorded in `report/ai_log.json` and
shown in the app's "AI log and assistant" tab. I also used a chat-based AI
assistant, outside the LangChain workflow, for environment setup.
The decisions, justifications, and interpretations are my own.

## Author
Bryan Martinez-Bautista