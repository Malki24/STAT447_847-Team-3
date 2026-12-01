# AI-assisted: ChatGPT (GPT-6) — verified by checking
# the design matrix rank, null-space dimension, and classification accuracy.

library(MASS)

#--------------------------------------------------
# 1. Prepare the design matrices
#--------------------------------------------------
load("Khan_simulated_data.RData")
# Include intercept
Xtr <- cbind(1, Z_train)
Xte <- cbind(1, Z_test)

n <- nrow(Xtr)
p <- ncol(Xtr)
K <- nlevels(y_train_sim)

#--------------------------------------------------
# 2. One-hot encode class labels
#--------------------------------------------------

class_levels <- levels(y_train_sim)

Ytr <- model.matrix(
  ~ factor(y_train_sim, levels = class_levels) - 1
)

#--------------------------------------------------
# 3. Fit unpenalized least-squares classifier
#--------------------------------------------------

beta_ols <- ginv(Xtr) %*% Ytr

#--------------------------------------------------
# 4. Training and test predictions
#--------------------------------------------------

train_scores <- Xtr %*% beta_ols
test_scores <- Xte %*% beta_ols

train_pred <- max.col(train_scores, ties.method = "first")
test_pred <- max.col(test_scores, ties.method = "first")

# Convert predicted indices to the original class labels
train_pred_class <- factor(
  class_levels[train_pred],
  levels = class_levels
)

test_pred_class <- factor(
  class_levels[test_pred],
  levels = class_levels
)

#--------------------------------------------------
# 5. Calculate accuracy
#--------------------------------------------------

train_accuracy <- mean(train_pred_class == y_train_sim)
test_accuracy <- mean(test_pred_class == y_test_sim)

cat("Training accuracy:", train_accuracy, "\n")
cat("Test accuracy:", test_accuracy, "\n")

#--------------------------------------------------
# 6. Training residual
#--------------------------------------------------

training_residual <- max(abs(train_scores - Ytr))

cat("Maximum training residual:",
    training_residual, "\n")

#--------------------------------------------------
# 7. Baseline accuracy
#--------------------------------------------------

majority_baseline <- max(
  prop.table(table(y_train_sim))
)

cat("Majority-class baseline:",
    majority_baseline, "\n")

cat("Uniform random accuracy:", 1/K, "\n")

#--------------------------------------------------
# 8. Examine design matrix rank
#--------------------------------------------------

sv <- svd(Xtr, nu = 0, nv = ncol(Xtr))

tol <- max(dim(Xtr)) * max(sv$d) *
  .Machine$double.eps

rank_X <- sum(sv$d > tol)

null_dimension <- ncol(Xtr) - rank_X

cat("Number of observations:", nrow(Xtr), "\n")
cat("Number of predictors including intercept:",
    ncol(Xtr), "\n")
cat("Rank of design matrix:", rank_X, "\n")
cat("Null space dimension:", null_dimension, "\n")

#--------------------------------------------------
# 9. Demonstrate non-identifiable coefficients
#--------------------------------------------------

if (null_dimension > 0) {
  
  null_space <- sv$v[
    , seq.int(rank_X + 1, ncol(Xtr)),
    drop = FALSE
  ]
  
  # Select one vector from the null space
  v <- null_space[, 1]
  
  # Construct an alternative coefficient matrix
  beta_ols_2 <- beta_ols +
    10 * tcrossprod(v, rep(1, K))
  
  # Compare coefficient matrices
  coefficient_difference <- sqrt(
    sum((beta_ols - beta_ols_2)^2)
  )
  
  cat("Difference between coefficient matrices:",
      coefficient_difference, "\n")
  
  # Compare training predictions
  scores_1 <- Xtr %*% beta_ols
  scores_2 <- Xtr %*% beta_ols_2
  
  cat("Maximum training prediction difference:",
      max(abs(scores_1 - scores_2)), "\n")
  
  # Compare test predictions
  test_scores_1 <- Xte %*% beta_ols
  test_scores_2 <- Xte %*% beta_ols_2
  
  cat("Maximum test prediction difference:",
      max(abs(test_scores_1 - test_scores_2)), "\n")
  
} else {
  cat("No non-trivial null space was detected.\n")
}

#--------------------------------------------------
# 10. Store results
#--------------------------------------------------

fit_model <- c(
  n = n,
  p = p,
  rank = rank_X,
  train_accuracy = train_accuracy,
  test_accuracy = test_accuracy,
  training_residual = training_residual,
  null_dimension = null_dimension
)

print(fit_model)

library(ISLR2)
library(MASS)

data(Khan)

#--------------------------------------------------
# 1. Prepare design matrices
#--------------------------------------------------

X_train_khan <- cbind(1, Khan$xtrain)
X_test_khan <- cbind(1, Khan$xtest)

y_train_khan <- factor(Khan$ytrain, levels = 1:4)
y_test_khan  <- factor(Khan$ytest, levels = 1:4)

n_khan <- nrow(X_train_khan)
p_khan <- ncol(X_train_khan)
K <- 4

colnames(X_train_khan) <- c(
  "(Intercept)",
  paste0("Gene", 1:ncol(Khan$xtrain))
)

colnames(X_test_khan) <- colnames(X_train_khan)

#--------------------------------------------------
# 2. One-hot encode class labels
#--------------------------------------------------

class_levels_khan <- levels(y_train_khan)

Ytr_khan <- model.matrix(
  ~ factor(y_train_khan, levels = class_levels_khan) - 1
)

#--------------------------------------------------
# 3. Fit unpenalized least-squares classifier
#--------------------------------------------------

beta_khan <- ginv(X_train_khan) %*% Ytr_khan

#--------------------------------------------------
# 4. Training and test predictions
#--------------------------------------------------

train_scores_khan <- X_train_khan %*% beta_khan
test_scores_khan  <- X_test_khan %*% beta_khan

train_pred_khan <- max.col(
  train_scores_khan,
  ties.method = "first"
)

test_pred_khan <- max.col(
  test_scores_khan,
  ties.method = "first"
)

train_pred_class_khan <- factor(
  class_levels_khan[train_pred_khan],
  levels = class_levels_khan
)

test_pred_class_khan <- factor(
  class_levels_khan[test_pred_khan],
  levels = class_levels_khan
)

#--------------------------------------------------
# 5. Calculate accuracy
#--------------------------------------------------

train_accuracy_khan <- mean(
  train_pred_class_khan == y_train_khan
)

test_accuracy_khan <- mean(
  test_pred_class_khan == y_test_khan
)

cat("Khan training accuracy:",
    train_accuracy_khan, "\n")

cat("Khan test accuracy:",
    test_accuracy_khan, "\n")

#--------------------------------------------------
# 6. Training residual
#--------------------------------------------------

training_residual_khan <- max(
  abs(train_scores_khan - Ytr_khan)
)

cat("Maximum training residual:",
    training_residual_khan, "\n")

#--------------------------------------------------
# 7. Baseline accuracy
#--------------------------------------------------

majority_baseline_khan <- max(
  prop.table(table(y_train_khan))
)

cat("Majority-class baseline:",
    majority_baseline_khan, "\n")

cat("Uniform random accuracy:",
    1 / K, "\n")

#--------------------------------------------------
# 8. Examine design matrix rank using SVD
#--------------------------------------------------

sv_khan <- svd(
  X_train_khan,
  nu = 0,
  nv = ncol(X_train_khan)
)

tol_khan <- max(dim(X_train_khan)) *
  max(sv_khan$d) *
  .Machine$double.eps

rank_khan <- sum(sv_khan$d > tol_khan)

null_dimension_khan <- ncol(X_train_khan) - rank_khan

cat("Number of observations:",
    n_khan, "\n")

cat("Number of predictors including intercept:",
    p_khan, "\n")

cat("Rank of design matrix:",
    rank_khan, "\n")

cat("Null space dimension:",
    null_dimension_khan, "\n")

#--------------------------------------------------
# 9. Demonstrate non-identifiability
#--------------------------------------------------

if (null_dimension_khan > 0) {
  
  # Extract the null space of the training design matrix
  null_space_khan <- sv_khan$v[
    ,
    seq.int(rank_khan + 1, ncol(X_train_khan)),
    drop = FALSE
  ]
  
  # Select one vector from the null space
  v_khan <- null_space_khan[, 1]
  
  # Construct an alternative coefficient matrix
  beta_khan_2 <- beta_khan +
    10 * tcrossprod(v_khan, rep(1, K))
  
  # Compare coefficient matrices
  coefficient_difference_khan <- sqrt(
    sum((beta_khan - beta_khan_2)^2)
  )
  
  cat("Difference between coefficient matrices:",
      coefficient_difference_khan, "\n")
  
  # Compare training predictions
  scores_khan_1 <- X_train_khan %*% beta_khan
  scores_khan_2 <- X_train_khan %*% beta_khan_2
  
  training_prediction_difference_khan <- max(
    abs(scores_khan_1 - scores_khan_2)
  )
  
  cat("Maximum training prediction difference:",
      training_prediction_difference_khan, "\n")
  
  # Compare test predictions
  test_scores_khan_1 <- X_test_khan %*% beta_khan
  test_scores_khan_2 <- X_test_khan %*% beta_khan_2
  
  test_prediction_difference_khan <- max(
    abs(test_scores_khan_1 - test_scores_khan_2)
  )
  
  cat("Maximum test prediction difference:",
      test_prediction_difference_khan, "\n")
  
} else {
  
  coefficient_difference_khan <- NA
  training_prediction_difference_khan <- NA
  test_prediction_difference_khan <- NA
  
  cat("No non-trivial null space was detected.\n")
}

#--------------------------------------------------
# 10. Store all results
#--------------------------------------------------

khan_results <- c(
  n = n_khan,
  p = p_khan,
  rank = rank_khan,
  null_dimension = null_dimension_khan,
  train_accuracy = train_accuracy_khan,
  test_accuracy = test_accuracy_khan,
  majority_baseline = majority_baseline_khan,
  uniform_random_accuracy = 1 / K,
  training_residual = training_residual_khan,
  coefficient_difference = coefficient_difference_khan,
  training_prediction_difference =
    training_prediction_difference_khan,
  test_prediction_difference =
    test_prediction_difference_khan
)

cat("\n========== KHAN DATA RESULTS ==========\n")
print(khan_results)
