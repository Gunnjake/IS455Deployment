# Condensed Fraud ML Playbook

A short step-by-step guide for building and maintaining your fraud detection system.

## 1. Finalize the label
Define fraud clearly in Supabase.
- `confirmed_fraud`
- `confirmed_legit`
- `pending_review`

Only train on confirmed labels.

## 2. Finalize the core tables
Make sure the normalized DB has the key tables needed:
- users
- purchases/orders
- order_items
- payments
- addresses
- fraud_reviews
- model_predictions (optional)

## 3. Build the training table
Create one denormalized table with **one row per purchase**.
Include only data that was known at the time of purchase.

## 4. Clean the data
For the training table:
- remove duplicates
- fix data types
- handle missing values
- drop ID-like columns
- remove leakage columns

## 5. Engineer the best fraud features
Start with practical features:
- account age
- prior order count
- purchase amount
- item count
- billing/shipping mismatch
- IP/location mismatch
- same IP order velocity
- time of purchase

## 6. Split the data correctly
Use a **time-based split** if possible:
- older data for training
- newer data for validation/test

Keep the final test set untouched until the end.

## 7. Train 3 model types
Start with:
- logistic regression
- random forest
- gradient boosting

## 8. Compare the models using the right metrics
Focus on:
- recall for fraud
- precision for fraud
- PR AUC
- confusion matrix

Do not use accuracy as the main metric.

## 9. Pick the first production model
Choose the model that gives the best balance of:
- fraud recall
- acceptable precision
- stable validation performance
- simple deployment

## 10. Save the model properly
Save:
- model artifact
- preprocessing pipeline
- feature list
- threshold
- metrics
- model version

## 11. Deploy scoring into the app
When a purchase happens:
- send purchase data to prediction service
- score the purchase
- store fraud probability and flag in Supabase
- show flagged purchases in admin console

## 12. Build the admin review loop
Admins should be able to mark each flagged purchase as:
- truly fraudulent
- not fraudulent

Write that decision back into Supabase.

## 13. Automate nightly retraining
Every night:
- pull latest normalized data from Supabase
- denormalize into one-row-per-purchase training data
- clean and rebuild features
- retrain the model
- compare it to the current production model

## 14. Only promote the new model if it passes
Replace the production model only if the new one is at least as good by your chosen metrics.
If not, keep the current production model.

## 15. Repeat the loop
The long-term cycle is:
1. purchases happen
2. model scores risk
3. admin reviews outcomes
4. corrected labels go back to Supabase
5. nightly retraining learns from better data
6. only good new models go live

## Simple build order
1. finalize schema
2. finalize fraud labels
3. build denormalized training table
4. clean data
5. engineer features
6. train and compare models
7. deploy first scoring model
8. build admin review screen
9. automate nightly retraining
10. add safe promotion rules

