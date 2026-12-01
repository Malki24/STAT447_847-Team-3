
# AI-assisted: ChatGPT (GPT-6) — verified by checking
# the repeated 5-fold CV procedure, selected C value, and test confusion matrix.

library(caret)
library(kernlab)
library(ISLR2)
library(dplyr)
library(ggplot2)
library(yardstick)

# ----------------------------------------------------------
# 1. Common tuning grid
# ----------------------------------------------------------

cost_grid <- expand.grid(
  C = 10^seq(-3, 1, length.out = 30)
)

# Repeated 5-fold cross-validation
ctrl <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 5,
  classProbs = FALSE,
  savePredictions = "final"
)

# ----------------------------------------------------------
# 2. SIMULATED DATA
# ----------------------------------------------------------

# Prepare predictors
X_train_sim_df <- as.data.frame(Z_train)
X_test_sim_df <- as.data.frame(Z_test)

# Assign gene names
colnames(X_train_sim_df) <- paste0(
  "Gene", seq_len(ncol(X_train_sim_df))
)

colnames(X_test_sim_df) <- colnames(X_train_sim_df)

# Prepare class labels
y_train_sim_factor <- factor(
  y_train_sim,
  levels = 1:4
)

y_test_sim_factor <- factor(
  y_test_sim,
  levels = 1:4
)

# Fit linear SVM using repeated 5-fold CV
set.seed(123)

svm_sim <- train(
  x = X_train_sim_df,
  y = y_train_sim_factor,
  method = "svmLinear",
  metric = "Accuracy",
  trControl = ctrl,
  tuneGrid = cost_grid,
  preProcess = c("center", "scale")
)

# Optimal cost
best_cost_sim <- svm_sim$bestTune$C

cat("\nSIMULATED DATA\n")
cat("Optimal SVM cost:", best_cost_sim, "\n")

# Best CV results
print(
  svm_sim$results[
    svm_sim$results$C == best_cost_sim,
    c("C", "Accuracy", "Kappa", "AccuracySD")
  ]
)

# ----------------------------------------------------------
# 3. SIMULATED DATA PREDICTIONS
# ----------------------------------------------------------

# Training predictions
svm_sim_train_pred <- predict(
  svm_sim,
  newdata = X_train_sim_df
)

# Test predictions
svm_sim_test_pred <- predict(
  svm_sim,
  newdata = X_test_sim_df
)

# Training and test accuracy
svm_sim_train_accuracy <- mean(
  svm_sim_train_pred == y_train_sim_factor
)

svm_sim_test_accuracy <- mean(
  svm_sim_test_pred == y_test_sim_factor
)

cat("Simulation training accuracy:",
    svm_sim_train_accuracy, "\n")

cat("Simulation test accuracy:",
    svm_sim_test_accuracy, "\n")

# Confusion matrix
svm_sim_confusion <- confusionMatrix(
  data = svm_sim_test_pred,
  reference = y_test_sim_factor
)

print(svm_sim_confusion)


# ----------------------------------------------------------
# 4. ORIGINAL KHAN DATA
# ----------------------------------------------------------

data(Khan)

# Prepare predictors
X_train_khan <- as.data.frame(Khan$xtrain)
X_test_khan <- as.data.frame(Khan$xtest)

# Assign gene names
colnames(X_train_khan) <- paste0(
  "Gene", seq_len(ncol(X_train_khan))
)

colnames(X_test_khan) <- colnames(X_train_khan)

# Prepare class labels
class_levels_khan <- levels(factor(Khan$ytrain))

y_train_khan <- factor(
  Khan$ytrain,
  levels = class_levels_khan
)

y_test_khan <- factor(
  Khan$ytest,
  levels = class_levels_khan
)

# ----------------------------------------------------------
# 5. FIT SVM USING REPEATED 5-FOLD CV
# ----------------------------------------------------------

set.seed(123)

svm_khan <- train(
  x = X_train_khan,
  y = y_train_khan,
  method = "svmLinear",
  metric = "Accuracy",
  trControl = ctrl,
  tuneGrid = cost_grid,
  preProcess = c("center", "scale")
)

# Optimal cost
best_cost_khan <- svm_khan$bestTune$C

cat("\nORIGINAL KHAN DATA\n")
cat("Optimal Khan SVM cost:",
    best_cost_khan, "\n")

# Best CV results
print(
  svm_khan$results[
    svm_khan$results$C == best_cost_khan,
    c("C", "Accuracy", "Kappa", "AccuracySD")
  ]
)

# ----------------------------------------------------------
# 6. KHAN DATA PREDICTIONS
# ----------------------------------------------------------

# Training predictions
svm_khan_train_pred <- predict(
  svm_khan,
  newdata = X_train_khan
)

# Test predictions
svm_khan_test_pred <- predict(
  svm_khan,
  newdata = X_test_khan
)

# Training and test accuracy
svm_khan_train_accuracy <- mean(
  svm_khan_train_pred == y_train_khan
)

svm_khan_test_accuracy <- mean(
  svm_khan_test_pred == y_test_khan
)

cat("Khan training accuracy:",
    svm_khan_train_accuracy, "\n")

cat("Khan test accuracy:",
    svm_khan_test_accuracy, "\n")

# Confusion matrix
svm_khan_confusion <- confusionMatrix(
  data = svm_khan_test_pred,
  reference = y_test_khan
)

print(svm_khan_confusion)


# ----------------------------------------------------------
# 7. FUNCTION TO CALCULATE PERFORMANCE METRICS
# ----------------------------------------------------------

get_test_metrics <- function(actual, predicted) {
  
  predictions <- data.frame(
    Class = factor(actual, levels = levels(actual)),
    .pred_class = factor(
      predicted,
      levels = levels(actual)
    )
  )
  
  dplyr::bind_rows(
    
    yardstick::accuracy(
      predictions,
      truth = Class,
      estimate = .pred_class
    ),
    
    yardstick::bal_accuracy(
      predictions,
      truth = Class,
      estimate = .pred_class
    ),
    
    yardstick::f_meas(
      predictions,
      truth = Class,
      estimate = .pred_class,
      estimator = "macro"
    ),
    
    yardstick::kap(
      predictions,
      truth = Class,
      estimate = .pred_class
    )
  )
}

# Test metrics: simulated data
sim_test_metrics <- get_test_metrics(
  y_test_sim_factor,
  svm_sim_test_pred
)

# Test metrics: Khan data
khan_test_metrics <- get_test_metrics(
  y_test_khan,
  svm_khan_test_pred
)

cat("\nSIMULATION TEST METRICS\n")
print(sim_test_metrics)

cat("\nKHAN TEST METRICS\n")
print(khan_test_metrics)


# ----------------------------------------------------------
# 8. CONFUSION MATRIX DATA
# ----------------------------------------------------------

sim_confusion_df <- as.data.frame(
  table(
    Truth = y_test_sim_factor,
    Prediction = svm_sim_test_pred
  )
)

khan_confusion_df <- as.data.frame(
  table(
    Truth = y_test_khan,
    Prediction = svm_khan_test_pred
  )
)

# SVM - Simulated data
svm_cm_sim <- confusionMatrix(
  data = factor(svm_pred_sim, levels = class_levels),
  reference = factor(y_test_sim, levels = class_levels)
)

print(svm_cm_sim)

# SVM - Khan data
svm_cm_khan <- confusionMatrix(
  data = factor(svm_pred_khan, levels = class_levels),
  reference = factor(Khan$ytest, levels = class_levels)
)

print(svm_cm_khan)

# Convert confusion matrix to a data frame
cm_data <- as.data.frame(svm_khan_confusion$table)

# Create the plot
ggplot(cm_data, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = Freq), size = 6, fontface = "bold") +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix: SVM (Khan Dataset)",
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
# 9. VARIABLE IMPORTANCE
# ----------------------------------------------------------

get_svm_importance <- function(model) {
  
  imp <- varImp(
    model,
    scale = FALSE
  )$importance
  
  importance_cols <- names(imp)[
    vapply(imp, is.numeric, logical(1))
  ]
  
  if ("Overall" %in% importance_cols) {
    
    imp$Overall <- imp$Overall
    
  } else {
    
    imp$Overall <- rowMeans(
      imp[, importance_cols, drop = FALSE],
      na.rm = TRUE
    )
  }
  
  imp$Gene <- rownames(imp)
  
  imp <- imp[
    order(imp$Overall, decreasing = TRUE),
  ]
  
  rownames(imp) <- NULL
  
  return(imp)
}

# Extract importance
svm_importance_sim <- get_svm_importance(svm_sim)

svm_importance_khan <- get_svm_importance(svm_khan)

# Top 30 genes
top_svm_sim <- head(svm_importance_sim, 30)

top_svm_khan <- head(svm_importance_khan, 30)


# ----------------------------------------------------------
# 10. VARIABLE IMPORTANCE PLOTS
# ----------------------------------------------------------

# Simulated data
plot_svm_importance_sim <- ggplot(
  top_svm_sim,
  aes(
    x = reorder(Gene, Overall),
    y = Overall
  )
) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Top 30 Important Genes - Simulated SVM",
    x = "Genes",
    y = "Importance"
  ) +
  theme_minimal()

# Khan data
plot_svm_importance_khan <- ggplot(
  top_svm_khan,
  aes(
    x = reorder(Gene, Overall),
    y = Overall
  )
) +
  geom_col(fill = "darkgreen") +
  coord_flip() +
  labs(
    title = "Top 30 Important Genes - Khan SVM",
    x = "Genes",
    y = "Importance"
  ) +
  theme_minimal()

# Display plots
print(plot_svm_importance_sim)
print(plot_svm_importance_khan)


# ----------------------------------------------------------
# 11. SUMMARY OF MODEL PERFORMANCE
# ----------------------------------------------------------

svm_performance_summary <- data.frame(
  
  Dataset = c("Simulated", "Khan"),
  
  Best_C = c(
    best_cost_sim,
    best_cost_khan
  ),
  
  CV_Accuracy = c(
    svm_sim$results$Accuracy[
      svm_sim$results$C == best_cost_sim
    ],
    svm_khan$results$Accuracy[
      svm_khan$results$C == best_cost_khan
    ]
  ),
  
  CV_Accuracy_SD = c(
    svm_sim$results$AccuracySD[
      svm_sim$results$C == best_cost_sim
    ],
    svm_khan$results$AccuracySD[
      svm_khan$results$C == best_cost_khan
    ]
  ),
  
  Training_Accuracy = c(
    svm_sim_train_accuracy,
    svm_khan_train_accuracy
  ),
  
  Test_Accuracy = c(
    svm_sim_test_accuracy,
    svm_khan_test_accuracy
  )
)

print(svm_performance_summary)


# ----------------------------------------------------------
# 12. SAVE RESULTS
# ----------------------------------------------------------

save(
  svm_sim,
  svm_khan,
  svm_performance_summary,
  sim_test_metrics,
  khan_test_metrics,
  sim_confusion_df,
  khan_confusion_df,
  svm_importance_sim,
  svm_importance_khan,
  plot_svm_importance_sim,
  plot_svm_importance_khan,
  file = "SVM_results.RData"
)
