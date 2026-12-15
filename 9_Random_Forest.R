
# AI-assisted: ChatGPT (GPT-6) — verified by checking
# the selected mtry value, cross-validation accuracy, and test predictions.

library(randomForest)
library(ggplot2)
library(caret)
library(dplyr)
library(ISLR2)

# ----------------------------------------------------------
# 1. SETTINGS
# ----------------------------------------------------------

REPEATS <- 5
NTREE <- 500

# Candidate values for the number of predictors considered
# at each split.
rf_grid <- expand.grid(
  mtry = c(5, 15, 30, 50, 100)
)

# Repeated 5-fold cross-validation
ctrl <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = REPEATS,
  classProbs = FALSE,
  savePredictions = "final"
)

# ----------------------------------------------------------
# 2. HELPER FUNCTIONS
# ----------------------------------------------------------

# Calculate test classification metrics
get_rf_test_metrics <- function(pred, truth) {
  
  pred <- factor(pred, levels = levels(truth))
  
  cm <- confusionMatrix(
    data = pred,
    reference = truth
  )
  
  by_class <- cm$byClass
  
  if (is.null(dim(by_class))) {
    by_class <- matrix(
      by_class,
      nrow = 1,
      dimnames = list(NULL, names(by_class))
    )
  }
  
  macro_mean <- function(name) {
    
    if (!name %in% colnames(by_class)) {
      return(NA_real_)
    }
    
    vals <- by_class[, name]
    
    if (all(is.na(vals))) {
      return(NA_real_)
    }
    
    mean(vals, na.rm = TRUE)
  }
  
  data.frame(
    Metric = c(
      "Accuracy",
      "Macro Balanced Accuracy",
      "Macro F1",
      "Cohen's Kappa"
    ),
    
    Estimate = c(
      as.numeric(cm$overall["Accuracy"]),
      macro_mean("Balanced Accuracy"),
      macro_mean("F1"),
      as.numeric(cm$overall["Kappa"])
    )
  )
}


# Extract and rank variable importance
get_rf_importance <- function(model) {
  
  imp <- as.data.frame(
    varImp(model, scale = FALSE)$importance
  )
  
  if (!"Overall" %in% names(imp)) {
    
    numeric_cols <- vapply(
      imp,
      is.numeric,
      logical(1)
    )
    
    imp$Overall <- rowMeans(
      imp[, numeric_cols, drop = FALSE],
      na.rm = TRUE
    )
  }
  
  imp$Gene <- rownames(imp)
  
  imp <- imp[
    order(imp$Overall, decreasing = TRUE),
    ,
    drop = FALSE
  ]
  
  rownames(imp) <- NULL
  
  return(imp)
}


# ----------------------------------------------------------
# 3. SIMULATED DATA: PREPARE TRAINING AND TEST DATA
# ----------------------------------------------------------

# Use the simulated objects created previously:
# Z_train, Z_test, y_train_sim, y_test_sim

X_train_sim <- as.data.frame(Z_train)
X_test_sim <- as.data.frame(Z_test)

y_train_sim <- factor(y_train_sim, levels = c(1, 2, 3, 4))
y_test_sim <- factor(y_test_sim, levels = levels(y_train_sim))

gene_names_sim <- paste0(
  "Gene_",
  seq_len(ncol(X_train_sim))
)

colnames(X_train_sim) <- gene_names_sim
colnames(X_test_sim) <- gene_names_sim


# ----------------------------------------------------------
# 4. SIMULATED DATA: MODEL TUNING AND FINAL FIT
# ----------------------------------------------------------

set.seed(123)

rf_sim <- train(
  x = X_train_sim,
  y = y_train_sim,
  method = "rf",
  metric = "Accuracy",
  trControl = ctrl,
  tuneGrid = rf_grid,
  ntree = NTREE,
  importance = TRUE
)

# Optimal mtry selected using repeated CV
best_mtry_sim <- rf_sim$bestTune$mtry

cat("Optimal simulated-data mtry:", best_mtry_sim, "\n")

print(rf_sim$results)


# Training and test predictions
rf_sim_train_pred <- predict(
  rf_sim,
  newdata = X_train_sim
)

rf_sim_test_pred <- predict(
  rf_sim,
  newdata = X_test_sim
)

# Training and test accuracy
rf_sim_train_accuracy <- mean(
  rf_sim_train_pred == y_train_sim
)

rf_sim_test_accuracy <- mean(
  rf_sim_test_pred == y_test_sim
)

cat("RF simulated training accuracy:",
    rf_sim_train_accuracy, "\n")

cat("RF simulated test accuracy:",
    rf_sim_test_accuracy, "\n")

# Test confusion matrix
rf_sim_test_cm <- confusionMatrix(
  rf_sim_test_pred,
  y_test_sim
)

print(rf_sim_test_cm)


# ----------------------------------------------------------
# 5. SIMULATED DATA: VARIABLE IMPORTANCE
# ----------------------------------------------------------

rf_importance_sim <- get_rf_importance(rf_sim)

top_rf_sim <- head(rf_importance_sim, 20)

print(top_rf_sim)

ggplot(
  top_rf_sim,
  aes(
    x = reorder(Gene, Overall),
    y = Overall
  )
) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Top 20 Important Genes: Simulated Data",
    x = "Gene",
    y = "Variable Importance"
  ) +
  theme_minimal()


# ----------------------------------------------------------
# 6. SIMULATED DATA: ADDITIONAL TEST METRICS
# ----------------------------------------------------------

rf_sim_test_metrics <- get_rf_test_metrics(
  rf_sim_test_pred,
  y_test_sim
)

print(rf_sim_test_metrics)

rf_sim_test_predictions <- data.frame(
  Observation = seq_along(y_test_sim),
  Class = as.character(y_test_sim),
  Predicted = as.character(rf_sim_test_pred),
  Correct = y_test_sim == rf_sim_test_pred
)

rf_sim_confusion_df <- as.data.frame(
  table(
    Truth = factor(
      rf_sim_test_predictions$Class,
      levels = levels(y_test_sim)
    ),
    Prediction = factor(
      rf_sim_test_predictions$Predicted,
      levels = levels(y_test_sim)
    )
  )
)


# ----------------------------------------------------------
# 7. KHAN DATASET: PREPARE TRAINING AND TEST DATA
# ----------------------------------------------------------

data(Khan, package = "ISLR2")

X_train_df <- as.data.frame(Khan$xtrain)
X_test_df <- as.data.frame(Khan$xtest)

y_train <- factor(Khan$ytrain)
y_test <- factor(
  Khan$ytest,
  levels = levels(y_train)
)

gene_names <- paste0(
  "Gene_",
  seq_len(ncol(X_train_df))
)

colnames(X_train_df) <- gene_names
colnames(X_test_df) <- gene_names


# ----------------------------------------------------------
# 8. KHAN DATASET: MODEL TUNING AND FINAL FIT
# ----------------------------------------------------------

set.seed(123)

rf_khan <- train(
  x = X_train_df,
  y = y_train,
  method = "rf",
  metric = "Accuracy",
  trControl = ctrl,
  tuneGrid = rf_grid,
  ntree = NTREE,
  importance = TRUE
)

# Optimal mtry selected using repeated CV
best_mtry_khan <- rf_khan$bestTune$mtry

cat("Optimal Khan mtry:", best_mtry_khan, "\n")

print(rf_khan$results)


# Training and test predictions
rf_khan_train_pred <- predict(
  rf_khan,
  newdata = X_train_df
)

rf_khan_test_pred <- predict(
  rf_khan,
  newdata = X_test_df
)

# Training and test accuracy
rf_khan_train_accuracy <- mean(
  rf_khan_train_pred == y_train
)

rf_khan_test_accuracy <- mean(
  rf_khan_test_pred == y_test
)

cat("RF Khan training accuracy:",
    rf_khan_train_accuracy, "\n")

cat("RF Khan test accuracy:",
    rf_khan_test_accuracy, "\n")

# Test confusion matrix
rf_khan_test_cm <- confusionMatrix(
  rf_khan_test_pred,
  y_test
)

print(rf_khan_test_cm)


# ----------------------------------------------------------
# 9. KHAN DATASET: VARIABLE IMPORTANCE
# ----------------------------------------------------------

rf_importance_khan <- get_rf_importance(rf_khan)

top_rf_khan <- head(rf_importance_khan, 20)

print(top_rf_khan)

ggplot(
  top_rf_khan,
  aes(
    x = reorder(Gene, Overall),
    y = Overall
  )
) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Top 20 Important Genes: Khan Dataset",
    x = "Gene",
    y = "Variable Importance"
  ) +
  theme_minimal()


# ----------------------------------------------------------
# 10. KHAN DATASET: ADDITIONAL TEST METRICS
# ----------------------------------------------------------

rf_khan_test_metrics <- get_rf_test_metrics(
  rf_khan_test_pred,
  y_test
)

print(rf_khan_test_metrics)

rf_khan_test_predictions <- data.frame(
  Observation = seq_along(y_test),
  Class = as.character(y_test),
  Predicted = as.character(rf_khan_test_pred),
  Correct = y_test == rf_khan_test_pred
)

rf_khan_confusion_df <- as.data.frame(
  table(
    Truth = factor(
      rf_khan_test_predictions$Class,
      levels = levels(y_test)
    ),
    Prediction = factor(
      rf_khan_test_predictions$Predicted,
      levels = levels(y_test)
    )
  )
)


# ----------------------------------------------------------
# 11. COMPARISON OF RANDOM FOREST PERFORMANCE
# ----------------------------------------------------------

rf_performance_summary <- data.frame(
  
  Dataset = c("Simulated", "Khan"),
  
  Best_mtry = c(
    best_mtry_sim,
    best_mtry_khan
  ),
  
  Trees = c(
    NTREE,
    NTREE
  ),
  
  CV_Accuracy = c(
    rf_sim$results$Accuracy[
      match(best_mtry_sim, rf_sim$results$mtry)
    ],
    rf_khan$results$Accuracy[
      match(best_mtry_khan, rf_khan$results$mtry)
    ]
  ),
  
  CV_Accuracy_SD = c(
    rf_sim$results$AccuracySD[
      match(best_mtry_sim, rf_sim$results$mtry)
    ],
    rf_khan$results$AccuracySD[
      match(best_mtry_khan, rf_khan$results$mtry)
    ]
  ),
  
  Training_Accuracy = c(
    rf_sim_train_accuracy,
    rf_khan_train_accuracy
  ),
  
  Test_Accuracy = c(
    rf_sim_test_accuracy,
    rf_khan_test_accuracy
  )
)

print(rf_performance_summary)

# Convert confusion matrix to a data frame
rf_cm_data <- as.data.frame(rf_khan_test_cm$table)

# Create the plot
ggplot(rf_cm_data, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = Freq), size = 6, fontface = "bold") +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix: Random Forest (Khan Dataset)",
    x = "Actual Class",
    y = "Predicted Class",
    fill = "Frequency"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(
      hjust = 0.5, face = "bold", size = 14
    ),
    axis.title = element_text(face = "bold", size = 12),
    axis.text = element_text(size = 11),
    panel.grid = element_blank()
  )


# ----------------------------------------------------------
# 12. SAVE RESULTS
# ----------------------------------------------------------

save(
  rf_sim,
  rf_khan,
  
  rf_sim_test_metrics,
  rf_khan_test_metrics,
  
  rf_sim_test_cm,
  rf_khan_test_cm,
  
  rf_importance_sim,
  rf_importance_khan,
  
  rf_sim_test_predictions,
  rf_khan_test_predictions,
  
  rf_sim_confusion_df,
  rf_khan_confusion_df,
  
  rf_performance_summary,
  
  file = "RandomForest_results.RData"
)
