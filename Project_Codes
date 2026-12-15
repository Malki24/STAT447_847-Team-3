# AI-assisted: ChatGPT (GPT-6) — verified by checking
# the dataset dimensions, class labels, and informative gene indices.


# Load Khan dataset (available in ISLR or ISLR2)
library(ISLR2)
data(Khan)

# 1. Combine original Khan train & test into the full empirical pool (N = 83, p = 2308)
X_khan_full <- rbind(Khan$xtrain, Khan$xtest)
N_total <- nrow(X_khan_full)   # 83 samples
p <- ncol(X_khan_full)         # 2308 genes

# 2. Define simulation parameters (matching your original setup)
set.seed(123)
n_train <- 60
n_test  <- 1000
K <- 4
s <- 8

# 2. Obtain original Khan class proportions
y_original <- factor(
  as.character(c(Khan$ytrain, Khan$ytest)),
  levels = as.character(1:K)
)

original_counts <- table(y_original)
target_prop <- as.numeric(original_counts) /
  sum(original_counts)

print(original_counts)
print(target_prop)

# 3. Construct Ground-Truth Signal Matrix (B_true)
B_true <- matrix(0, nrow = p, ncol = K)
true_variables  <- c(5, 20, 100, 250, 400, 650, 900, 1200)
class_variables <- split(true_variables, rep(1:K, each = 2))
true_effects    <- c(1.5, -1.2, 1.3, -1.5, 1.2, -1.4, 1.5, -1.2)

for (k in 1:K) {
  idx <- class_variables[[k]]
  B_true[idx, k] <- true_effects[((k - 1) * 2 + 1):(k * 2)]
}

# 4. Split the real Khan pool into disjoint Train & Test background pools
# Prevents any real patient profile from appearing in both train and test
pool_train_idx <- sample(1:N_total, size = 60, replace = FALSE)
pool_test_idx  <- setdiff(1:N_total, pool_train_idx) # remaining 23 samples

# 5. Subsample rows to build background noise matrices
# Train: sample without replacement (exact subset of 60 real profiles)
sub_train_idx <- sample(pool_train_idx, size = n_train, replace = FALSE)

# Test: sample with replacement from the held-out 23 profiles to get n_test = 1000
sub_test_idx  <- sample(pool_test_idx, size = n_test, replace = TRUE)

X_train_sim <- X_khan_full[sub_train_idx, ]
X_test_sim  <- X_khan_full[sub_test_idx, ]

# 6. Assign new randomized, balanced class labels (nullifies original tumor classes)
y_train_sim <- factor(sample(rep(1:K, length.out = n_train)), levels = 1:K)
y_test_sim  <- factor(sample(rep(1:K, length.out = n_test)),  levels = 1:K)


# Step 1: Standardize predictors using training background only

gene_mean <- colMeans(X_train_sim)
gene_sd <- apply(X_train_sim, 2, sd)

# Avoid division by zero
gene_sd[gene_sd == 0] <- 1

Z_train <- scale(X_train_sim,
                 center = gene_mean,
                 scale = gene_sd)

Z_test <- scale(X_test_sim,
                center = gene_mean,
                scale = gene_sd)


# Step 2: Calculate class-specific linear predictors

eta_train <- Z_train %*% B_true
eta_test  <- Z_test %*% B_true


# Step 3: Softmax function

softmax <- function(eta) {
  eta_shift <- sweep(
    eta, 1, apply(eta, 1, max), "-"
  )
  eta_exp <- exp(eta_shift)
  eta_exp / rowSums(eta_exp)
}

# Step 4: Calibrate class intercepts using training data
# Target: original Khan class proportions

objective <- function(a_free, eta, target) {
  
  alpha <- c(a_free, 0)
  
  eta_adj <- sweep(eta, 2, alpha, "+")
  
  row_max <- apply(eta_adj, 1, max)
  
  log_sum_exp <- row_max +
    log(rowSums(exp(sweep(eta_adj, 1, row_max, "-"))))
  
  mean(log_sum_exp) - sum(target * alpha)
}


gradient <- function(a_free, eta, target) {
  
  alpha <- c(a_free, 0)
  
  P <- softmax(sweep(eta, 2, alpha, "+"))
  
  colMeans(P)[1:(K - 1)] -
    target[1:(K - 1)]
}


# Estimate intercepts using training data only

intercept_fit <- optim(
  par = rep(0, K - 1),
  fn = objective,
  gr = gradient,
  eta = eta_train,
  target = target_prop,
  method = "BFGS",
  control = list(maxit = 5000, reltol = 1e-12)
)

alpha <- c(intercept_fit$par, 0)

print(alpha)

# Step 5: Calculate class probabilities

P_train <- softmax(sweep(eta_train, 2, alpha, "+"))
P_test  <- softmax(sweep(eta_test, 2, alpha, "+"))

# Step 6: Generate class labels

draw_labels <- function(P) {
  
  labels <- apply(P, 1, function(prob) {
    
    sample.int(
      n = ncol(P),
      size = 1,
      prob = prob
    )
  })
  factor(labels, levels = 1:K)
}


y_train_sim <- draw_labels(P_train)
y_test_sim  <- draw_labels(P_test)

# Check class distributions

table(y_train_sim)
table(y_test_sim)

# Verify dimensions and class balance
dim(X_train_sim)     # 60 x 2308
dim(X_test_sim)      # 1000 x 2308

colnames(X_train_sim) <- paste0("Gene",1:p)
colnames(X_test_sim) <- paste0("Gene",1:p)

# summary(apply(P_train, 1, max))
# summary(apply(P_test, 1, max))

save(
  Z_train,
  Z_test,
  y_train_sim,
  y_test_sim,
  B_true,
  true_variables,
  true_effects,
  alpha,
  P_train,
  P_test,
  target_prop,
  file = "Khan_simulated_data.RData"
)

