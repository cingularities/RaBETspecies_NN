###############################################
# SCRIPT C: Train Neural Network Classifier + Apply to Snyder Stack
#
# Requires (both written by Script A):
#   - Snyder_trainingindices.csv
#   - Snyder_FusedPredictorStack.tif
#
# Uses nnet (single hidden-layer feedforward net) -- the standard
# lightweight choice for tabular multi-class classification in R.
# Unlike random forest, neural nets are NOT scale-invariant, so every
# predictor must be normalized using the SAME scaling for both training
# and the raster stack at prediction time.
###############################################

library(terra)
library(nnet)

output_dir <- "//snre-gaea/Projects/superfund/outputs/snyder/"


###############################################
# 1. Load training data + fused predictor stack from Script A
###############################################
trainData_snyder <- read.csv(file.path(output_dir, "Snyder_trainingindices.csv"))
trainData_snyder$class <- as.factor(trainData_snyder$class)

snyder_stack_clip <- rast(file.path(output_dir, "Snyder_FusedPredictorStack.tif"))

predictor_cols <- setdiff(names(trainData_snyder), "class")

cat("Training rows:", nrow(trainData_snyder), "\n")
cat("Predictors:", paste(predictor_cols, collapse = ", "), "\n")
print(table(trainData_snyder$class))

if (!identical(sort(predictor_cols), sort(names(snyder_stack_clip)))) {
  stop("Predictor names in training data don't match fused stack layers.")
}


###############################################
# 2. Normalize predictors (min-max scaling to 0-1)
# CRITICAL: store the min/max from TRAINING data only, then apply the
# exact same transform to the raster stack later. Never re-derive
# min/max from the raster -- that would use different scaling than
# what the model was trained on and silently corrupt predictions.
###############################################
scale_params <- lapply(trainData_snyder[predictor_cols], function(x) {
  c(min = min(x, na.rm = TRUE), max = max(x, na.rm = TRUE))
})

cat("Scaling parameters (min/max per predictor):\n")
print(do.call(rbind, scale_params))

normalize <- function(x, mn, mx) (x - mn) / (mx - mn)

trainData_scaled <- trainData_snyder
for (col in predictor_cols) {
  trainData_scaled[[col]] <- normalize(trainData_snyder[[col]],
                                       scale_params[[col]]["min"],
                                       scale_params[[col]]["max"])
}

# Save scaling params so they can be re-applied to the raster stack later,
# or reused without re-deriving them if this script is re-run
saveRDS(scale_params, file.path(output_dir, "NN_scale_params.rds"))


###############################################
# 3. Train/test split
###############################################
set.seed(42)
train_idx <- sample(seq_len(nrow(trainData_scaled)), size = 0.7 * nrow(trainData_scaled))
train_set <- trainData_scaled[train_idx, ]
test_set  <- trainData_scaled[-train_idx, ]

cat("Train rows:", nrow(train_set), "| Test rows:", nrow(test_set), "\n")


###############################################
# 4. Train neural network (single hidden layer)
# size = number of hidden units -- tune this; more units = more capacity
# but risk of overfitting given likely limited training points.
# decay = weight decay (L2 regularization) -- higher = more regularization.
###############################################
set.seed(42)
nn_model <- nnet(
  class ~ .,
  data      = train_set,
  size      = 10,      # hidden units -- tune (try 5-20 depending on data size)
  decay     = 0.01,    # regularization -- tune (try 0.001-0.1)
  maxit     = 500,
  trace     = TRUE,
  MaxNWts   = 10000
)

cat("\nFinal training error (deviance):", nn_model$value, "\n")


###############################################
# 5. Evaluate on held-out test set
###############################################
test_pred <- predict(nn_model, newdata = test_set, type = "class")
test_pred <- factor(test_pred, levels = levels(test_set$class))

conf_mat <- table(Predicted = test_pred, Actual = test_set$class)
cat("\nConfusion matrix (test set):\n")
print(conf_mat)

overall_accuracy <- sum(diag(conf_mat)) / sum(conf_mat)
cat("\nOverall test accuracy:", round(overall_accuracy * 100, 2), "%\n")


###############################################
# 6. Retrain on FULL training data for the final model
###############################################
set.seed(42)
nn_model_final <- nnet(
  class ~ .,
  data      = trainData_scaled,
  size      = 10,
  decay     = 0.01,
  maxit     = 500,
  trace     = FALSE,
  MaxNWts   = 10000
)

saveRDS(nn_model_final, file.path(output_dir, "NN_model_8predictors.rds"))
cat("Model saved to NN_model_8predictors.rds\n")


###############################################
# 7. Apply the SAME scaling to the raster stack, then predict
###############################################
snyder_stack_scaled <- snyder_stack_clip
for (col in predictor_cols) {
  mn <- scale_params[[col]]["min"]
  mx <- scale_params[[col]]["max"]
  snyder_stack_scaled[[col]] <- (snyder_stack_clip[[col]] - mn) / (mx - mn)
}

# terra::predict passes extra args (like type="class") straight to predict.nnet
snyder_classification_nn <- terra::predict(
  snyder_stack_scaled,
  nn_model_final,
  type = "class",
  na.rm = TRUE
)

windows()
plot(snyder_classification_nn, main = "Snyder Vegetation Classification (Neural Net)")

writeRaster(snyder_classification_nn,
            file.path(output_dir, "Snyder_Classification_NN_Clipped.tif"),
            overwrite = TRUE)

message("Neural net classification complete. Written to: ",
        file.path(output_dir, "Snyder_Classification_NN_Clipped.tif"))
message("Estimated test accuracy: ", round(overall_accuracy * 100, 2), "%")