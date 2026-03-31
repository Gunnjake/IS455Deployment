# CRISP-DM Machine Learning Pipeline Guide

## Purpose

This guide synthesizes the uploaded textbook chapters into a single step-by-step framework for building a complete, professional machine learning pipeline using CRISP-DM. It is written so an AI agent or analyst can use it as an execution guide from problem framing through deployment readiness.

The emphasis is on:
- disciplined CRISP-DM workflow
- rigorous data cleaning and data quality handling
- feature engineering grounded in statistical analysis
- model selection based on objective evaluation, not preference
- leakage prevention, reproducibility, and defensible decision-making

---

# 1. Business Understanding

## 1.1 Define the problem before touching the data

Start by translating the vague business request into a precise analytical problem.

Clarify:
- the decision to be improved
- the stakeholder who will use the result
- the action that will follow from the result
- whether the goal is **prediction**, **classification**, or **explanation/causal insight**
- the expected business value of improvement
- the operational constraints: latency, interpretability, fairness, compliance, retraining frequency, compute budget

## 1.2 Choose the project type

Decide which of these two modes you are in:

### A. Explanatory / decision-support project
Use when the main goal is to understand drivers, interpret coefficients, support policy, or explain why an outcome changes.

Priorities:
- interpretability
- valid assumptions
- defensible variable selection
- statistical inference

### B. Predictive / ML pipeline project
Use when the main goal is accurate generalization to unseen data.

Priorities:
- out-of-sample performance
- leakage prevention
- repeatable preprocessing
- robust validation
- deployment feasibility

## 1.3 Define success criteria

Write success criteria at three levels:

### Business success
Examples:
- reduce churn by 5%
- detect more fraud at the same false-positive cost
- improve demand forecast accuracy enough to reduce stockouts

### Analytical success
Examples:
- regression RMSE below baseline by at least 15%
- classifier ROC AUC above 0.85
- recall for the fraud class above 0.80

### Operational success
Examples:
- scoring latency under 200 ms
- weekly retraining feasible
- explanation available for each decision

## 1.4 State assumptions and risks early

Document:
- what outcome is being predicted
- how it is measured
- whether labels are noisy or delayed
- known sampling bias
- possible leakage sources
- ethical, legal, or governance concerns

---

# 2. Data Understanding

## 2.1 Inventory the available data

For every source, document:
- source name
- owner
- time coverage
- grain of the data
- primary keys / join keys
- refresh frequency
- whether the source is historical, real-time, or static

Possible sources include:
- CSV, Excel, JSON, SQLite, relational databases
- APIs
- manually collected business data

## 2.2 Load data into a reproducible tabular structure

Use Pandas DataFrames as the central working structure.

Immediately inspect:
- shape
- first rows
- column names
- dtypes
- missingness
- duplicate rows
- uniqueness of identifier fields
- target distribution

## 2.3 Confirm unit of analysis

Before modeling, verify that each row represents the intended unit:
- customer
- loan
- transaction
- patient
- household
- day

A surprising amount of modeling failure comes from the wrong row grain.

## 2.4 Perform univariate exploration

For each feature, profile it according to type.

### Numeric features
Compute and inspect:
- count
- missing count and percent
- mean, median, std
- min, max, quartiles
- skewness
- outliers
- histogram / boxplot

### Categorical features
Compute and inspect:
- number of unique values
- top categories and frequencies
- rare categories
- missing count and percent
- whether levels should be consolidated

### Date/time features
Check:
- parse success
- invalid dates
- date range
- seasonality potential
- whether timestamps imply leakage

## 2.5 Perform bivariate exploration against the label

Use statistics matched to data type.

### Numeric feature vs numeric label
- scatterplot
- Pearson correlation
- optionally Spearman if monotonic but non-linear

### Categorical feature vs numeric label
- group means / medians
- bar plots / boxplots
- ANOVA F-statistic

### Categorical feature vs categorical label
- contingency tables
- chi-square test
- heatmap

### Numeric feature vs categorical label
- grouped distribution plots
- group summary statistics
- ANOVA or equivalent screening

## 2.6 Ask data-quality questions before modeling

Do not move forward until you can answer:
- Is the label valid and available at prediction time?
- Are there duplicate records?
- Are there post-outcome columns that leak future information?
- Are there IDs, timestamps, or free-text fields that are proxies for the answer?
- Are there enough examples of each class?
- Is the data-generating process biased or unstable?

---

# 3. Data Acquisition and Integration

## 3.1 Read from files cleanly

Support common formats:
- CSV
- Excel
- JSON
- SQLite / SQL

Best practices:
- use explicit file paths
- store raw imports separately from cleaned data
- preserve raw files unchanged
- standardize import options for NA values, date parsing, and encodings

## 3.2 Use APIs when available

Prefer APIs over scraping when possible.

For API ingestion:
- document endpoint and parameters
- inspect response status codes
- parse JSON carefully
- handle pagination
- authenticate securely
- convert responses to DataFrames
- log request assumptions and refresh dates

## 3.3 Integrate datasets carefully

Before joining tables:
- verify join keys
- inspect one-to-one vs one-to-many relationships
- check duplicate keys
- validate row counts before and after merging
- confirm that joining does not duplicate target labels unintentionally

---

# 4. Data Preparation and Cleaning

This is often the most time-intensive and high-impact phase.

## 4.1 Start with structural cleaning

Apply these checks first:
- standardize column names
- trim whitespace
- fix obvious type issues
- remove empty columns
- remove columns with extremely high missingness if they are unusable
- remove constant columns
- remove almost-all-unique columns when they behave like IDs
- remove duplicate rows where appropriate

## 4.2 Handle missing data systematically

Treat missingness as an analytical decision, not a cosmetic issue.

### A. Measure missingness
For every column, compute:
- missing count
- missing percent
- whether missingness is random, structurally meaningful, or suspicious

### B. Choose a strategy by context

#### Drop the column when:
- missingness is extreme and the variable has low value
- the feature is mostly unusable
- it behaves like an identifier or sparse artifact

#### Drop rows when:
- the dataset is large
- row loss is small
- missingness affects only a few records

#### Impute numeric values using:
- median as the default robust option
- mean only when distribution is approximately symmetric and outliers are limited
- model-based or grouped imputation when justified

#### Impute categorical values using:
- most frequent category
- explicit `Unknown` / `Missing` category when missingness may itself be informative

#### Add missingness indicators when:
- missingness may carry predictive signal
- the absence of information is meaningful

## 4.3 Treat outliers with judgment

Do not remove outliers automatically.

For each suspected outlier, ask:
- Is it a data entry error?
- Is it a valid but rare business event?
- Will removing it distort reality?
- Is a robust transformation better than deletion?

Possible treatments:
- correct obvious data errors
- cap / winsorize in selected predictive contexts
- transform skewed distributions
- keep valid extremes when they represent real business behavior

## 4.4 Correct skewed numeric distributions

Transform when skewness harms modeling or inference.

Common choices:
- log transform for strongly right-skewed positive data
- square root for moderate skew
- Box-Cox for positive data only
- Yeo-Johnson when zeros or negatives exist

Use transformations for these reasons:
- stabilize variance
- improve residual behavior in linear models
- reduce influence of extreme values
- improve downstream model fit

Do not transform blindly. Compare:
- original skewness vs transformed skewness
- interpretability tradeoffs
- effect on validation performance

## 4.5 Parse dates and times into usable features

Raw date strings are rarely model-ready.

Possible derived features:
- year
- month
- day of week
- quarter
- hour
- season
- age of record relative to a reference date
- elapsed time between events

Guardrail:
- only use time information available at prediction time
- avoid using future dates or post-event timestamps

## 4.6 Bin or consolidate categories when justified

Use category consolidation when:
- categories are too rare
- levels are unstable across folds
- dimensionality becomes excessive

Strategy:
- keep meaningful common categories
- group rare levels into `Other`
- document the cutoff rule

## 4.7 Bin numeric variables only when it adds value

Possible reasons:
- business interpretability
- nonlinear threshold effects
- compatibility with simple scorecards

But do not bin numerics prematurely if it destroys signal. Continuous variables often carry more information than bins.

## 4.8 Encode categorical variables appropriately

### One-hot encoding
Use for nominal categories in most predictive workflows.

### Drop one dummy for linear regression / causal interpretation
Do this to avoid perfect multicollinearity in classical regression.

### Ordinal encoding
Use only when the category truly has order.

## 4.9 Scale numeric features when needed

Scaling is important for models sensitive to feature magnitude, such as:
- logistic regression
- linear regression with coefficient comparability goals
- k-nearest neighbors
- support vector machines
- regularized models

Scaling is usually unnecessary for tree-based models.

## 4.10 Build cleaning into reusable functions or pipelines

Prefer repeatable preprocessing over ad hoc notebook edits.

A good preparation pipeline should be:
- automated
- dynamic across datasets
- error-resistant
- modular
- testable

---

# 5. Feature Engineering

Feature engineering should be driven by domain meaning and statistical evidence.

## 5.1 Principles

Create new features when they:
- better represent the underlying process
- make nonlinearity easier for simpler models to capture
- improve signal-to-noise ratio
- improve out-of-sample performance
- clarify explanatory relationships

Avoid features that:
- leak future information
- duplicate the label
- are just IDs or row keys
- are proxies for the outcome created after the fact

## 5.2 Common feature engineering patterns

### Ratios and rates
Examples:
- debt-to-income ratio
- conversion rate
- utilization rate
- price per unit

### Interactions
Useful when the effect of one variable depends on another.

Examples:
- age × smoker
- marketing spend × region
- tenure × usage frequency

### Nonlinear terms
Especially useful for linear models.

Examples:
- squared term
- cubic term
- log(feature)
- spline-like handcrafted bins

### Aggregations
Examples:
- customer lifetime totals
- rolling averages
- prior transaction counts
- claim frequency over 90 days

### Time-derived features
Examples:
- recency
- frequency
- seasonality indicators
- lagged values when time ordering is valid

### Missingness flags
Sometimes the absence of information is predictive.

## 5.3 Use EDA to justify engineered features

Before keeping a new feature, ask:
- Does it reflect a plausible mechanism?
- Does bivariate analysis show relationship to the target?
- Does it reduce residual structure or improve CV metrics?
- Does it introduce multicollinearity or instability?

## 5.4 Causal vs predictive feature engineering

### For explanatory / causal projects
Prefer features that are:
- interpretable
- theoretically defensible
- temporally valid
- not mediators, colliders, or proxies for the outcome

### For predictive projects
Prefer features that:
- improve cross-validated performance
- remain available at scoring time
- do not leak future information
- are stable enough for deployment

---

# 6. Feature Selection

Feature selection is not one universal recipe. It depends on the project goal.

## 6.1 For predictive modeling

A feature deserves to stay if it improves generalization.

Use:
- filter methods for quick screening
- wrapper methods for performance-based subset search
- embedded methods for model-driven selection
- permutation importance for model-agnostic importance

### Filter methods
Use for initial screening:
- variance threshold
- univariate tests
- correlation screening

### Wrapper methods
Use for performance-driven subset selection:
- RFECV
- sequential feature selection

### Embedded methods
Use when the model performs selection internally:
- L1-regularized models
- tree-based importance with caution

## 6.2 For causal / explanatory modeling

A feature deserves to stay if it improves interpretability and validity.

Use:
- domain reasoning first
- VIF and collinearity checks
- theory-driven exclusion of mediators, colliders, and proxies

Remember:
- low p-value alone is not a good selection rule
- causal selection cannot be fully automated

## 6.3 Put feature selection inside the pipeline

Never perform selection on the full dataset before cross-validation.

Correct rule:
- every step that learns from data must happen inside the training fold only

That includes:
- imputation
- scaling
- encoding
- feature selection
- target-aware transformations

---

# 7. Train / Validation / Test Strategy

## 7.1 Freeze the test set early

Best practice for small and medium datasets:
1. split once into train and final test
2. do all selection and tuning on the training data only
3. evaluate once on the untouched test set at the end

## 7.2 Choose the right split method

### Standard random split
Use when rows are i.i.d. and no grouping or time structure exists.

### Stratified split
Use for classification to preserve class proportions.

### Group-based split
Use when observations from the same entity should not appear in both train and validation.

### Time-based split
Use for forecasting or any time-dependent prediction problem.

Never shuffle away the temporal structure when future prediction is the real task.

---

# 8. Modeling Strategy

## 8.1 Build a baseline first

Always start with a simple baseline.

Examples:
- mean predictor for regression
- majority class predictor for classification
- basic linear / logistic regression
- shallow decision tree

A model is not useful just because it is complex. It must beat the baseline meaningfully.

## 8.2 Match algorithm to problem structure

## For numeric outcomes (regression)

### Linear regression / multiple linear regression
Best when:
- interpretability matters
- relationships are reasonably linear
- sample size is moderate
- you want a strong baseline

Strengths:
- simple
- transparent
- fast

Weaknesses:
- struggles with strong nonlinearity and interactions unless engineered manually
- sensitive to assumptions for causal interpretation

### Decision trees for regression
Best when:
- thresholds and interactions matter
- relationships are nonlinear
- interpretability of small trees is useful

Strengths:
- handles nonlinearity naturally
- handles interactions automatically
- little preprocessing required

Weaknesses:
- unstable
- high variance
- easy to overfit
- usually weaker than ensembles

## For categorical outcomes (classification)

### Logistic regression
Best when:
- need probability estimates
- want a strong interpretable baseline
- data is not too nonlinear

Strengths:
- stable
- interpretable coefficients
- well-understood

Weaknesses:
- linear decision boundary
- may underfit complex problems

### Classification decision trees
Best when:
- nonlinear rules and interactions matter
- explainable if-then logic is useful

Weaknesses:
- overfitting risk
- instability

### Ensembles
Use when single models leave performance on the table.

#### Bagging / random forests
Best for reducing variance of unstable learners like trees.

#### Boosting / gradient boosting
Best for improving performance by sequentially correcting errors.

#### Stacking
Best when different model families make complementary mistakes.

Use ensembles when:
- predictive performance is the priority
- data complexity is high
- you can tolerate reduced interpretability

---

# 9. Statistical Modeling and Diagnostics

This section matters most for explanatory / causal linear models.

## 9.1 Multiple linear regression mechanics

For classical explanatory regression, inspect:
- coefficient signs and magnitudes
- p-values
- confidence intervals
- R² and adjusted R²
- MAE and RMSE

## 9.2 Diagnose assumptions when using regression for explanation

Core diagnostics:
- normality of residuals
- multicollinearity
- autocorrelation
- linearity
- homoscedasticity

## 9.3 Normality

Use:
- histograms
- Q-Q plots
- Omnibus / related tests

Potential remedies:
- transform the label
- reconsider model specification

## 9.4 Multicollinearity

Use:
- correlation heatmaps
- VIF

Potential remedies:
- drop redundant variables
- combine overlapping variables
- avoid dummy traps

## 9.5 Linearity

Use:
- residual vs fitted plots

Potential remedies:
- polynomial terms
- transformed variables
- interaction terms
- alternate models if structure is strongly nonlinear

## 9.6 Homoscedasticity

Check whether residual spread changes across fitted values.

Potential remedies:
- transform label
- reconsider features
- use robust alternatives if needed

## 9.7 Important distinction

For **prediction**, perfect classical assumptions matter less.
For **explanation**, diagnostics matter much more because interpretation depends on them.

---

# 10. Evaluation Framework

## 10.1 Use the right metric for the task

## Regression metrics
- MAE: average absolute error, easy to interpret
- RMSE: penalizes large errors more heavily
- R²: proportion of variance explained, useful but not sufficient alone

## Classification metrics
- accuracy: useful only when classes are reasonably balanced
- precision: important when false positives are costly
- recall: important when false negatives are costly
- F1: balances precision and recall
- ROC AUC: ranking quality across thresholds
- log loss: probability quality / calibration-sensitive
- confusion matrix: class-specific error analysis
- balanced accuracy: useful with class imbalance

## 10.2 Start with cross-validation for reliable estimates

A single split can be misleading.

Use:
- K-Fold for generic regression
- StratifiedKFold for classification
- GroupKFold for grouped data
- TimeSeriesSplit for ordered time data

Report:
- mean CV score
- standard deviation across folds

## 10.3 Diagnose underfitting and overfitting

### Learning curves
Use to determine whether performance is limited by:
- too little data
- high bias / too-simple model
- high variance / overfitting

### Validation curves
Use to inspect sensitivity to one hyperparameter at a time.

Pattern logic:
- low train and low validation: underfitting
- high train and much lower validation: overfitting
- high validation across a broad range: stable region

## 10.4 Hyperparameter tuning

Use structured search rather than manual guesswork.

### Grid search
Use when:
- a few important hyperparameters exist
- the search region is narrow and well justified

### Randomized search
Use when:
- the search space is larger
- compute budget matters
- rough exploration is needed before narrowing ranges

## 10.5 Nested cross-validation

Use when you need especially rigorous performance estimation.

Outer loop:
- estimates performance

Inner loop:
- performs tuning

This reduces optimistic bias when reporting final model quality.

---

# 11. Model Selection Rules

Model selection should be evidence-based.

## 11.1 Select models using multiple criteria

Choose the final model by considering:
- validation performance
- score stability across folds
- business metric alignment
- interpretability requirements
- training and inference cost
- operational simplicity
- robustness to data drift

## 11.2 Recommended selection process

1. Establish baseline.
2. Compare a small, diverse set of candidate models.
3. Evaluate each with the same preprocessing and CV framework.
4. Inspect learning and validation curves.
5. Tune promising models.
6. Prefer the simplest model that achieves near-best validation performance.
7. Evaluate exactly once on the held-out test set.

## 11.3 When to prefer simpler models

Prefer the simpler model when it has:
- similar validation performance
- better stability
- easier deployment
- easier explanation
- lower maintenance cost

## 11.4 When to prefer ensembles

Prefer ensembles when:
- single models underperform meaningfully
- the problem is highly nonlinear
- class decision boundaries are complex
- predictive accuracy matters more than transparency

---

# 12. Final Pipeline Construction

## 12.1 Build one reproducible end-to-end pipeline

A professional ML pipeline should include:
1. column selection
2. train/test split logic
3. preprocessing by feature type
4. feature engineering
5. feature selection if used
6. model estimator
7. evaluation workflow
8. saved configuration and random seed

## 12.2 Typical scikit-learn structure

- `ColumnTransformer` for numeric vs categorical branches
- `Pipeline` for sequencing preprocessing + model
- CV tools for evaluation and tuning

## 12.3 Minimum reproducibility standard

Always save:
- random seed
- feature list
- preprocessing rules
- imputation strategy
- encoding choices
- scaling choices
- selected model and hyperparameters
- evaluation metrics
- data version and date range

---

# 13. Deployment Readiness Checklist

Before deployment, confirm:
- all features used at training time are available at scoring time
- no leakage variables remain
- preprocessing is serialized with the model
- input schema is defined
- output schema is defined
- thresholds are documented
- fallback behavior exists for bad or missing inputs
- monitoring plan exists
- ownership is clear

Possible deployment outputs:
- batch scoring file
- dashboard or report
- API endpoint
- embedded business application

---

# 14. Monitoring and Lifecycle Mindset

Even if full MLOps is out of scope, every serious pipeline should define:
- performance monitoring
- input drift checks
- class balance drift checks
- calibration checks for classifiers
- retraining triggers
- rollback or alert process

Models fail silently when these are ignored.

---

# 15. Step-by-Step Master Workflow for an AI Agent

## Step 1: Frame the problem
- identify decision, label, prediction horizon, stakeholders, and success metrics
- decide explanatory vs predictive mode

## Step 2: Load and catalog the data
- ingest all relevant sources
- document shape, schema, keys, refresh dates, and row grain

## Step 3: Audit data quality
- inspect dtypes, missingness, duplicates, invalid values, outliers, and potential leakage

## Step 4: Run univariate EDA
- profile numeric, categorical, and date features
- summarize distributions and anomalies

## Step 5: Run label-aware bivariate EDA
- compute type-appropriate relationship statistics
- visualize strongest and weakest relationships

## Step 6: Clean structure and types
- standardize names and dtypes
- drop empty, constant, ID-like, and unusable columns

## Step 7: Handle missing data
- choose row-drop, column-drop, imputation, and missing-indicator strategies using documented rules

## Step 8: Treat skew and outliers
- transform only when statistically and operationally justified
- compare before/after behavior

## Step 9: Engineer features
- create ratios, interactions, nonlinear terms, aggregates, time features, and category consolidations when justified

## Step 10: Split data correctly
- freeze a final test set
- use stratified/group/time-aware splitting as appropriate

## Step 11: Build preprocessing pipelines
- numeric: impute, optionally scale, optionally transform
- categorical: impute, encode, optionally consolidate rare levels
- place all learned steps inside the pipeline

## Step 12: Fit baseline models
- baseline heuristic
- simple linear / logistic regression
- shallow tree if relevant

## Step 13: Fit candidate models
- choose diverse models matched to problem type
- keep preprocessing and scoring consistent

## Step 14: Evaluate with cross-validation
- report mean and std across folds
- use business-aligned metrics

## Step 15: Diagnose model behavior
- learning curves for bias/variance
- validation curves for hyperparameter sensitivity
- regression diagnostics if explanatory linear modeling is used

## Step 16: Tune promising models
- use grid search or randomized search within compute budget
- avoid tuning on the test set

## Step 17: Perform feature selection carefully
- predictive: CV-based performance selection
- causal: VIF + domain reasoning
- keep selection inside the pipeline

## Step 18: Select the final model
- choose the simplest model with strong, stable validation performance and acceptable operational tradeoffs

## Step 19: Evaluate once on the untouched test set
- report final metrics and compare to validation expectations
- explain any drop from CV to test

## Step 20: Document deployment assumptions
- required inputs, preprocessing, model version, threshold rules, known limitations, monitoring plan

---

# 16. Practical Guardrails

## Never do these
- do not choose models based on training score alone
- do not perform imputation, scaling, or feature selection on the full dataset before splitting
- do not keep post-outcome features
- do not assume correlation implies causation
- do not prefer a complex model without a measurable gain
- do not use accuracy alone on imbalanced classes
- do not trust a single lucky train/test split

## Always do these
- align the workflow with the real business question
- inspect data before modeling
- document assumptions and transformations
- use pipelines for repeatability
- evaluate with cross-validation when appropriate
- protect the final test set
- compare against a baseline
- prefer statistical evidence over intuition

---

# 17. One-Sentence Philosophy

A professional CRISP-DM machine learning pipeline is not just a model. It is a disciplined decision system that begins with correct problem framing, passes through statistically grounded data preparation and feature design, uses leakage-safe evaluation and selection, and ends with a reproducible solution that can be trusted outside the notebook.

