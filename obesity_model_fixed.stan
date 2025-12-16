
data {
  int<lower=0> N;                    // Number of observations
  int<lower=0,upper=1> Obesity[N];   // Binary outcome: Obesity (1) or Not (0)
  vector<lower=0>[N] Height;         // Fixed: Height
  vector<lower=0>[N] Weight;         // Fixed: Weight
  int<lower=0,upper=1> Gender[N];    // Fixed: Gender (0/1)
  int<lower=0,upper=1> FamilyHistory[N]; // Fixed: Family History (0/1)
  vector[N] FAVC;                    // High caloric food (0/1)
  vector[N] FCVC;                    // Frequency of vegetables
  vector[N] NCP;                     // Number of main meals
  vector[N] CAEC;                    // Food between meals (0/1)
  vector[N] CH2O;                    // Water consumption
  vector[N] CALC;                    // Alcohol consumption (0/1)
  vector[N] SCC;                     // Calorie monitoring (0/1)
  vector[N] FAF;                     // Physical activity
  vector[N] TUE;                     // Time using technology
}
parameters {
  real alpha;                        // Intercept
  real beta_favc;                    // Coefficient for FAVC
  real beta_fcvc;                    // Coefficient for FCVC
  real beta_ncp;                     // Coefficient for NCP
  real beta_caec;                    // Coefficient for CAEC
  real beta_ch2o;                    // Coefficient for CH2O
  real beta_calc;                    // Coefficient for CALC
  real beta_scc;                     // Coefficient for SCC
  real beta_faf;                     // Coefficient for FAF
  real beta_tue;                     // Coefficient for TUE
}
model {
  // Priors
  alpha ~ normal(0, 5);
  beta_favc ~ normal(0, 1);
  beta_fcvc ~ normal(0, 1);
  beta_ncp ~ normal(0, 1);
  beta_caec ~ normal(0, 1);
  beta_ch2o ~ normal(0, 1);
  beta_calc ~ normal(0, 1);
  beta_scc ~ normal(0, 1);
  beta_faf ~ normal(0, 1);
  beta_tue ~ normal(0, 1);

  // Likelihood
  for (n in 1:N) {
    real p = inv_logit(
      alpha +
      0.5 * Height[n] +              // Fixed: Height
      0.5 * Weight[n] +              // Fixed: Weight
      0.5 * Gender[n] +              // Fixed: Gender
      0.5 * FamilyHistory[n] +       // Fixed: Family History
      beta_favc * FAVC[n] +
      beta_fcvc * FCVC[n] +
      beta_ncp * NCP[n] +
      beta_caec * CAEC[n] +
      beta_ch2o * CH2O[n] +
      beta_calc * CALC[n] +
      beta_scc * SCC[n] +
      beta_faf * FAF[n] +
      beta_tue * TUE[n]
    );
    Obesity[n] ~ bernoulli(p);
  }
}
generated quantities {
  vector[N] y_rep;                  // Posterior predictive samples
  for (n in 1:N)
    y_rep[n] = bernoulli_rng(inv_logit(
      alpha +
      0.5 * Height[n] +
      0.5 * Weight[n] +
      0.5 * Gender[n] +
      0.5 * FamilyHistory[n] +
      beta_favc * FAVC[n] +
      beta_fcvc * FCVC[n] +
      beta_ncp * NCP[n] +
      beta_caec * CAEC[n] +
      beta_ch2o * CH2O[n] +
      beta_calc * CALC[n] +
      beta_scc * SCC[n] +
      beta_faf * FAF[n] +
      beta_tue * TUE[n]
    ));
}

