# STAGE B2 - Random Forest with Breiman & Cutler's ORIGINAL code
#
# Package: randomForest (CRAN) - "Fortran original by Leo Breiman and Adele Cutler,
#          R port by Andy Liaw and Matthew Wiener"
#   CRAN:   https://CRAN.R-project.org/package=randomForest
#   Source: https://github.com/cran/randomForest  (src/rfsub.f = original Fortran,
#           "Copyright (C) 2001-7 Leo Breiman and Adele Cutler")
#   Original home: https://www.stat.berkeley.edu/~breiman/RandomForests/
#
# Uses the SAME molecules, descriptors, FRUITY label, development pool, inner folds
# and locked test fold as Stage B (outputs/partition.csv).
#
# Run from the historic_rf folder:  Rscript src/stage_b2_original_breiman_rf.R

library(randomForest)

d <- read.csv("outputs/partition.csv")
desc <- c("MolWt", "NumHDonors", "NumHAcceptors", "TPSA", "MolLogP",
          "NumRotatableBonds", "HeavyAtomCount", "RingCount")
d$y <- factor(d$FRUITY, levels = c(0, 1))
dev  <- d[d$partition == "dev", ]
test <- d[d$partition == "test", ]

# same recipe as the proposal: 500 trees, sqrt(8) = 2 variables per split,
# bootstrap, grow full trees (nodesize 1), balanced class weights, seed 42
fit_rf <- function(train) {
  n <- table(train$y)
  set.seed(42)
  randomForest(x = train[, desc], y = train$y,
               ntree = 500, mtry = floor(sqrt(length(desc))),
               replace = TRUE, nodesize = 1,
               classwt = as.numeric(sum(n) / (2 * n)))
}

# 1) out-of-fold scores on the development data (used only to pick the threshold)
dev$score <- NA
for (k in 0:4) {
  m <- fit_rf(dev[dev$inner_fold != k, ])
  idx <- dev$inner_fold == k
  dev$score[idx] <- predict(m, dev[idx, desc], type = "prob")[, "1"]
}

# 2) final model on all development data, scored once on the locked test fold
t0 <- Sys.time()
m <- fit_rf(dev)
fit_s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
test$score <- predict(m, test[, desc], type = "prob")[, "1"]

out <- rbind(data.frame(canon = dev$canon, group = dev$group, FRUITY = dev$FRUITY,
                        score = dev$score, set = "dev_oof"),
             data.frame(canon = test$canon, group = test$group, FRUITY = test$FRUITY,
                        score = test$score, set = "test"))
write.csv(out, "outputs/stage_b2_original_rf_scores.csv", row.names = FALSE)

writeLines(c(paste("R version:", R.version.string),
             paste("randomForest version:", packageVersion("randomForest")),
             paste("final fit seconds:", round(fit_s, 2)),
             paste("OOB error (final model):", round(tail(m$err.rate[, "OOB"], 1), 4))),
           "outputs/stage_b2_run_info.txt")

print(m)
cat("Saved outputs/stage_b2_original_rf_scores.csv\n")
