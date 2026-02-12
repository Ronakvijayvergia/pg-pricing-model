# Pricing Corridor Solving Logic — Technical Explanation

## Overview

The Pricing Corridor determines the **price boundaries** within which a brand's Volume Share stays within ±0.5 or ±1.0 share points of the predicted mid-point. This document explains how the code algebraically inverts the Log-Linear regression equation to solve for price.

---

## The Log-Linear Model

The Base Model regression produces:

```
ln(Y) = β₀ + β₁·ln(X₁) + β₂·ln(X₂) + … + βₖ·ln(Xₖ)
```

Where:
- **Y** = Volume Share (dependent variable)
- **X₁** = Own Brand Price
- **X₂ … Xₖ** = Competitor Brand Prices
- **β₀** = Intercept (constant)
- **β₁ … βₖ** = Elasticity coefficients

In exponentiated form: `Y = exp(β₀) · X₁^β₁ · X₂^β₂ · … · Xₖ^βₖ`

---

## Step 1: Establish the Mid-Point

The mid-point is the predicted Volume Share when all prices are set to their **trailing-period averages** (last 6 months for monthly data, last 24 weeks for weekly data):

```python
ln(Ŷ_mid) = β₀ + β₁·ln(X̄₁) + β₂·ln(X̄₂) + … + βₖ·ln(X̄ₖ)
Ŷ_mid = exp(ln(Ŷ_mid))
```

---

## Step 2: Define Corridor Targets

For each corridor band, we define the **target Volume Share**:

| Scenario | Target Y |
|----------|----------|
| Lower bound (−1.0) | Ŷ_mid − 1.0 |
| Lower bound (−0.5) | Ŷ_mid − 0.5 |
| Mid-point | Ŷ_mid |
| Upper bound (+0.5) | Ŷ_mid + 0.5 |
| Upper bound (+1.0) | Ŷ_mid + 1.0 |

---

## Step 3: Solve for Own Brand Price

To find the Own Brand price that produces a target Volume Share, we **hold all competitor prices at their means** and solve the equation for X₁:

```
ln(Y_target) = β₀ + β₁·ln(X₁) + β₂·ln(X̄₂) + … + βₖ·ln(X̄ₖ)
```

Rearranging:

```
β₁·ln(X₁) = ln(Y_target) − β₀ − Σᵢ₌₂ᵏ βᵢ·ln(X̄ᵢ)

ln(X₁) = [ln(Y_target) − β₀ − Σ βᵢ·ln(X̄ᵢ)] / β₁

X₁ = exp(ln(X₁))
```

This is implemented in `solve_corridor_price()`.

---

## Step 4: Solve for Competitor Price

The same approach works in reverse: hold Own Brand and all other competitors at their means, solve for one competitor price Xⱼ:

```
ln(Xⱼ) = [ln(Y_target) − β₀ − β₁·ln(X̄₁) − Σᵢ≠ⱼ βᵢ·ln(X̄ᵢ)] / βⱼ

Xⱼ = exp(ln(Xⱼ))
```

This is implemented in `solve_corridor_comp()`.

---

## Step 5: Competitive Aggregate Index Corridor

For the Competitive Aggregate model:

```
ln(Y) = α₀ + α₁·ln(CompAggIndex)
```

Solving for the index:

```
ln(CompAggIndex) = [ln(Y_target) − α₀] / α₁
CompAggIndex = exp(ln(CompAggIndex))
```

Since `CompAggIndex = OwnPrice / CompAggPrice`, the implied Own Price is:

```
OwnPrice = CompAggIndex × CompAggPrice_mean
```

This is implemented in `solve_corridor_agg_index()`.

---

## Key Assumptions

1. **Ceteris paribus**: When solving for one brand's price, all other prices are held at their trailing-period averages.
2. **Log-linearity**: The relationship is stable in log-log space. The exponentiation back to level prices is valid only within the observed data range.
3. **Share-point shifts are in level terms**: The ±0.5 and ±1.0 are added/subtracted from the level (exp-transformed) Volume Share, then re-logged to solve the equation. This is consistent with the CBA document's methodology.
