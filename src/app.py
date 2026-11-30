import json
import os
import pandas as pd
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Lean Mass Analysis", layout="wide")
st.title("Lean Mass Fitness Analytics")

raw = pd.read_csv("data/fitness.csv")
df = pd.read_csv("data/clean.csv")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "EDA", "Statistical tests", "Models",
     "AI log and assistant", "Conclusions"]
)

with tab1:
    st.header("Dataset overview")

    st.subheader("Research question")
    st.write("After excluding body-composition and body-size columns, how much of the "
             "variation in lean body mass can be explained by demographics, workout "
             "habits, and nutrition?")
    st.write("My proposal asked whether workout frequency and macronutrients predict "
             "lean mass. Following instructor feedback, I started with a correlation "
             "heatmap across all attributes and refined the question. I found that "
             "lean mass is calculated from weight and fat percentage, so those "
             "columns could not be used as predictors.")

    st.write("Source: Smart Fitness & Nutrition Analytics Dataset (Hugging Face).")
    st.write(f"Raw data: {raw.shape[0]} rows, {raw.shape[1]} columns. "
             f"Cleaned data: {df.shape[0]} rows, {df.shape[1]} columns.")
    st.write("Missing values found: " + str(int(raw.isna().sum().sum())))
    st.subheader("First rows")
    st.dataframe(df.head())
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe().T)

with tab2:
    st.header("Exploratory data analysis")

    st.subheader("Missing values and data quality")
    st.write("No missing values and no duplicate rows were found in the raw data. "
             "Problems found and fixed (each decision is logged in the AI log tab): "
             "one constant column dropped, tiny negative values clipped to 0, "
             "two noisy whole-number columns rounded, and two uninformative "
             "columns dropped.")

    st.subheader("Distribution of lean mass")
    st.image("figures/lean_mass_hist.png", caption="Histogram of lean_mass_kg for all 20,000 people")
    st.write("Lean mass ranges from about 31 to 90 kg with a mean of 53.8 kg. " \
    "The mean is above the median (51.2 kg), so the distribution has a right skewed tail. " \
    "Most people fall between about 45 and 62 kg.")

    st.subheader("Group-by summaries")
    st.image("figures/lean_mass_by_group.png",
             caption="Mean lean mass by workout frequency and experience level")
    freq = df.groupby("Workout_Frequency (days/week)")["lean_mass_kg"].agg(["count", "mean", "std"]).round(2)
    st.dataframe(freq)
    st.write("Mean lean mass differs by less than 2 kg across workout-frequency groups (53.1 to 54.9 kg) and experience levels (53.0 to 54.6 kg), so these habits " \
    "show little relationship with lean mass in this dataset. The spread within " \
    "groups narrows as frequency and experience rise (standard deviation falls from 13.9 kg at 2 days to 9.0 kg at 5 days), " \
    "meaning heavier training groups are more similar to each other, even though their averages are close.")

    st.subheader("Outliers")
    st.image("figures/boxplots.png", caption="Boxplots of key variables (IQR rule)")
    st.write("Using the IQR rule, Age, Height, Water_Intake, and Session_Duration have no outliers. Calories_Burned (2.5%) and Proteins, Carbs, and Fats (about 2% each) " \
    "have a small share of high values, and lean_mass_kg has 17 outliers (0.1%). The values stay within plausible ranges, so they look like the tails of the " \
    "distributions and not errors. I kept them, because removing them would discard real data and Random Forest is not sensitive to them.")

    st.subheader("Correlations")
    st.image("figures/corr_heatmap.png", caption="Correlation heatmap of all numeric columns")
    st.write("Lean mass is almost perfectly related to body weight (r = 0.982) and is also strongly related to Calories (0.963), BMI (0.769), protein_per_kg (0.722), " \
    "cal_balance (0.708), and Fat_Percentage (0.659). We found that lean_mass_kg equals Weight x (1 - Fat_Percentage/100) exactly, and that Calories correlates " \
    "0.978 with Weight, so these columns describe body size rather than habits and are excluded from the models. Among the remaining columns, only Height (0.477) "
    "and Water_Intake (0.435) show a moderate relationship with lean mass. The workout and nutrition columns are close to zero (Workout_Frequency 0.025, " \
    "Proteins, Carbs, and Fats about -0.002), so they carry little linear signal.")

with tab3:
    st.header("Statistical analysis and hypothesis testing")
    st.write("With 20,000 rows, even tiny effects can be statistically significant, "
             "so I report effect sizes (r squared) next to p-values.")

    freq_groups = [g["lean_mass_kg"] for _, g in df.groupby("Workout_Frequency (days/week)")]
    exp_groups = [g["lean_mass_kg"] for _, g in df.groupby("Experience_Level")]

    st.subheader("Test 1: ANOVA, lean mass by workout frequency")
    f, p = stats.f_oneway(*freq_groups)
    st.write("**H0:** mean lean mass is equal across the four workout-frequency groups.")
    st.write("**Why this test:** I am comparing the means of a continuous variable across more than two groups.")
    st.write(f"**Result:** F = {f:.2f}, p = {p:.2e}")
    st.write("**Interpretation:** The group means differ by under 2 kg, and the groups explain only about 0.2% of the variation, " \
    "so the difference is real but small. With 20,000 rows, even a small gap becomes significant.")

    st.subheader("Test 2: ANOVA, lean mass by experience level")
    f, p = stats.f_oneway(*exp_groups)
    st.write("**H0:** mean lean mass is equal across the three experience levels.")
    st.write("**Why this test:** Same reasoning as Test 1, with three groups.")
    st.write(f"**Result:** F = {f:.2f}, p = {p:.2e}")
    st.write("**Interpretation:** The effect is tiny (about 0.25% of the variation), so this is statistical significance " \
    "without practical significance.")

    st.subheader("Test 3: Pearson correlation with lean mass")
    st.write("**H0:** the correlation is 0.")
    st.write("**Why this test:** Both variables are numeric.")
    rows = []
    for col in ["Workout_Frequency (days/week)", "Proteins", "Carbs", "Fats"]:
        r, p = stats.pearsonr(df[col], df["lean_mass_kg"])
        rows.append({"column": col, "r": round(r, 4),
                     "p-value": f"{p:.3g}", "r squared": round(r ** 2, 6)})
    st.dataframe(pd.DataFrame(rows))
    st.write("**Interpretation:** There is no evidence that macronutrient intake relates to lean mass in this dataset. Workout frequency is statistically significant but " \
    "explains less than 0.1% of the variation (r squared = 0.0006), so the effect is not practically meaningful.")

    st.subheader("Test 4: Levene's test, spread of lean mass by workout frequency")
    w, p = stats.levene(*freq_groups)
    st.write("**H0:** the variance of lean mass is equal across the workout-frequency groups.")
    st.write("**Why this test:** ANOVA assumes equal variances, and the standard deviations in my group table differed.")
    st.write(f"**Result:** W = {w:.2f}, p = {p:.2e}")
    st.write("**Interpretation:** Lean mass is much more spread out for people who train 2 days a week than for people who train 5 days a week. " \
    "This also means the ANOVA assumption is not fully met, though the p-values are small enough that the conclusion is unlikely to change.")

with tab4:
    st.header("Machine learning models")
    st.write("Baseline model: Linear Regression. Advanced model: Random Forest. "
             "Both use an 80/20 train/test split and 5-fold cross-validation.")

    st.subheader("Columns excluded from the models")
    st.write("Weight, Fat_Percentage, BMI, and BMI_calc were excluded because lean mass "
             "is calculated from weight and fat percentage (target leakage). "
             "protein_per_kg was excluded because it contains weight. Calories and "
             "cal_balance were excluded because Calories correlates 0.978 with Weight. "
             "Each decision is logged in the AI tab.")

    st.subheader("Results")
    results = pd.read_csv("report/model_results.csv")
    st.dataframe(results)
    st.write("Random Forest outperforms Linear Regression on every feature set. "
             "On habit columns alone, Linear Regression explains almost nothing "
             "(R2 = 0.005), matching my correlation and hypothesis tests, while "
             "Random Forest reaches R2 = 0.885 (MAE 2.7 kg). Adding Age and Height "
             "raises Random Forest to 0.979 (MAE 1.3 kg), and adding Water_Intake "
             "gives 0.981. Cross-validated R2 closely matches the test R2, so the "
             "results are not an artifact of one split.")

    st.subheader("Why does Random Forest beat Linear Regression on habits alone?")
    st.write("The gap between the two models on habits alone is the main finding. "
             "No group of habit columns explains it by itself (macros alone: "
             "R2 = -0.02; session duration, meals, and workout frequency: 0.21; "
             "all eight habit columns: 0.88), so the pattern comes from "
             "combinations of columns that a linear model cannot capture. I could "
             "not identify the exact mechanism. Because the dataset appears to be "
             "synthetic, this may reflect how the data was generated, so I do not "
             "treat it as evidence that habits cause lean mass.")

    st.subheader("Feature importance")
    st.image("figures/feature_importance.png",
             caption="Random Forest feature importance (feature set C)")
    st.write("The forest relies most on Water_Intake and Height (about 0.26 each), "
             "followed by Session_Duration and Age (about 0.13 each). Water_Intake "
             "and Height both correlate with body weight, so their importance may "
             "reflect body size and not habits. Among the habit columns, "
             "Session_Duration matters most, the three macros contribute a little "
             "(about 0.05 each), and Workout_Frequency, my original variable of "
             "interest, is small (about 0.03). Calories_Burned has almost no "
             "importance. Feature importance shows which columns the model used to "
             "predict, not which ones cause lean mass.")

with tab5:
    st.header("AI-assisted analysis")
    st.write("Every AI interaction below went through LangChain and the Gemini API. "
             "For each decision I wrote a prompt, evaluated the response, and "
             "recorded whether I accepted, modified, or rejected it.")

    st.subheader("AI interaction log")
    log_path = "report/ai_log.json"
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            log = json.load(f)
        for i, entry in enumerate(log, 1):
            label = entry["decision"] if entry["decision"] else "pending"
            with st.expander(f"{i}. {entry['step']} ({label})", expanded=True):
                st.write("**Prompt:** " + entry["question"])
                st.write("**AI response:**")
                st.markdown(entry["ai_response"])
                st.write("**Decision:** " + entry["decision"])
                st.write("**My justification:** " + entry["justification"])
    else:
        st.write("No AI log found.")

    st.subheader("Ask the AI assistant")
    st.write("Ask Gemini a question about this project. It runs through the same "
             "LangChain chain used for the analysis decisions.")
    question = st.text_input("Your question")
    if st.button("Ask Gemini") and question:
        try:
            from ai_assistant import ask_ai
            context = ("Project: predicting lean_mass_kg from workout, nutrition, and "
                       "demographic columns in a synthetic fitness dataset of 20,000 "
                       "rows. Weight, Fat_Percentage, BMI, Calories, and related "
                       "columns were excluded because they leak the target or track "
                       "body size. Habit columns show almost no linear relationship "
                       "with lean mass, but Random Forest reaches R2 of 0.88 on them.")
            st.markdown(ask_ai(question, context, step="AI assistant tab"))
        except Exception:
            st.error("Gemini is unavailable right now (it may be busy or out of "
                     "quota). Please try again later.")

with tab6:
    st.header("Conclusions")

    st.subheader("Research question")
    st.write("After excluding body-composition and body-size columns, how much of the "
             "variation in lean body mass can be explained by demographics, workout "
             "habits, and nutrition?")

    st.subheader("Main findings")
    st.write("1. Lean mass is calculated from weight and fat percentage (correlation "
             "1.0, difference 0.0 kg), and Calories tracks weight (r = 0.978), so "
             "these columns were excluded as leakage.")
    st.write("2. Workout frequency, experience, and macros show almost no linear "
             "relationship with lean mass (r squared under 0.1%).")
    st.write("3. Random Forest reaches R2 = 0.88 on habit columns where Linear "
             "Regression gets 0.005, so the pattern comes from combinations of columns.")

    st.subheader("Limitations")
    st.write("The dataset appears to be synthetic, so patterns may reflect how it was "
             "generated and not real physiology. I could not identify the mechanism "
             "behind the Random Forest result. The results show association, not "
             "causation. Water_Intake and Height partly track body size, so their "
             "importance should not be read as a habit effect.")

    st.subheader("How AI helped")
    st.write("Gemini, through LangChain, helped with data cleaning, "
             "leakage, outliers, test choice, and model design. I accepted some "
             "advice, modified some, and rejected some, for example its expected R2 "
             "values and the change of target to FFMI.")

    st.subheader("Code repository")
    st.write("GitHub repository: "
             "https://github.com/BryanMartinez-Bautista/lean-mass-fitness-analytics")