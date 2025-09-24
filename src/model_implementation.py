"""
Cohort-Level ROI Prediction Model Implementation

This implementation focuses on direct cohort-level modeling rather than 
loan-level → aggregate approach due to data horizon limitations discovered 
during analysis (uniform loan-level ROI = -1.0 within 180-day timeframe).

Uses composition and early behavioral features with Leave-One-Out CV 
appropriate for small cohort sample sizes.

"""

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import LeaveOneOut
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import xgboost as xgb

warnings.filterwarnings('ignore')


class CohortROIPredictor:
    """
    Cohort-level ROI prediction model using composition and behavioral features.
    
    Implements Leave-One-Out cross-validation for robust evaluation with small
    sample sizes and provides uncertainty quantification via conformal prediction.
    """
    
    def __init__(self, decision_days=30, horizon_days=180):
        """
        Initialize the predictor with temporal parameters.
        
        Args:
            decision_days (int): Days after batch start for decision point
            horizon_days (int): Days after batch start for ROI evaluation
        """
        self.decision_days = decision_days
        self.horizon_days = horizon_days
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = None
        self.feature_columns = None
        
        # Initialize candidate models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the candidate models for evaluation."""
        self.models = {
            'RandomForest': RandomForestRegressor(
                n_estimators=100, 
                max_depth=3, 
                random_state=42
            ),
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100, 
                max_depth=3, 
                learning_rate=0.1, 
                random_state=42
            ),
            'Ridge': Ridge(alpha=1.0, random_state=42)
        }
    
    def load_data(self, cohort_features_path):
        """
        Load and prepare cohort-level features and targets.
        
        Args:
            cohort_features_path (str): Path to cohort features CSV file
            
        Returns:
           tuple: (X, y) features and target
        """
        print("Loading cohort-level data...")
        
        # Load engineered features
        df = pd.read_csv(cohort_features_path)
        
        # DEBUG: Show available columns
        print("Available columns:", df.columns.tolist())
        
        # AUTO-DETECT ROI column (flexible approach)
        if 'roi_at_horizon' in df.columns:
            roi_col = 'roi_at_horizon'
        else:
            # Try common variations
            potential_cols = ['roi_h', 'roi', 'roi_horizon', 'roi_180', 'target', 'return']
            found = [col for col in potential_cols if col in df.columns]
            
            if found:
                roi_col = found[0]
                print(f"Using ROI column: '{roi_col}'")
            else:
                print("Available columns:", df.columns.tolist())
                raise ValueError("No ROI target column found. Check your CSV column names.")
        
        print(f"Dataset shape: {df.shape}")
        print(f"Number of cohorts: {len(df)}")
        print(f"ROI range: {df[roi_col].min():.3f} to {df[roi_col].max():.3f}")
        
        # Enhanced feature engineering - interaction terms
        print("Creating interaction features...")
        df['size_x_avgrate'] = df['batch_size'] * df['avg_rate']
        df['size_x_avgamt'] = df['batch_size'] * df['avg_amt']
        df['size_x_pctactive'] = df['batch_size'] * df['pct_active']
        df['amt_per_loan'] = df['avg_amt'] / (df['num_loans'] + 1e-6)
        df['size_efficiency'] = df[roi_col] / (df['batch_size'] + 1e-6)  # Use roi_col variable
        
        # Prepare features and target
        exclude_cols = ['batch', roi_col, 'allowlisted_date', 'decision_date', 'horizon_date']
        
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        X = df[self.feature_columns]
        y = df[roi_col]  # FIX: Use roi_col variable, not 'roi_col' string
        
        print(f"Features: {len(self.feature_columns)}")
        print(f"Enhanced features: {len(self.feature_columns)} (added 5 interaction terms)")
        
        return X, y

    
    def evaluate_model(self, model, X, y, model_name, use_scaling=False):
        """
        Evaluate model using Leave-One-Out cross-validation.
        
        Args:
            model: Sklearn-compatible model
            X (pd.DataFrame): Features
            y (pd.Series): Target
            model_name (str): Name for reporting
            use_scaling (bool): Whether to apply feature scaling
            
        Returns:
            dict: Evaluation metrics and predictions
        """
        print(f"Evaluating {model_name} with Leave-One-Out CV...")
        
        loo = LeaveOneOut()
        predictions = []
        actuals = []
        
        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            if use_scaling:
                scaler = StandardScaler()
                X_train_scaled = pd.DataFrame(
                    scaler.fit_transform(X_train), 
                    columns=X_train.columns,
                    index=X_train.index
                )
                X_test_scaled = pd.DataFrame(
                    scaler.transform(X_test),
                    columns=X_test.columns,
                    index=X_test.index
                )
                model.fit(X_train_scaled, y_train)
                pred = model.predict(X_test_scaled)[0]
            else:
                model.fit(X_train, y_train)
                pred = model.predict(X_test)[0]
            
            predictions.append(pred)
            actuals.append(y_test.iloc[0])
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # Calculate metrics
        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        
        print(f"{model_name:12} - MAE: {mae:.6f}, R²: {r2:.6f}, RMSE: {rmse:.6f}")
        
        return {
            'model': model_name,
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'predictions': predictions,
            'actuals': actuals
        }
    
    def fit(self, X, y):
        """
        Fit all models and select the best one based on MAE.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
        """
        print("=" * 60)
        print("COHORT-LEVEL DIRECT MODELING")
        print("=" * 60)
        
        results = {}
        
        # Evaluate all models
        for name, model in self.models.items():
            use_scaling = (name == 'Ridge')
            result = self.evaluate_model(model, X, y, name, use_scaling)
            results[name] = result
        
        # Select best model
        self.best_model_name = min(results.keys(), key=lambda k: results[k]['mae'])
        best_mae = results[self.best_model_name]['mae']
        
        print(f"\nBest Model: {self.best_model_name} (MAE: {best_mae:.6f})")
        
        # Train best model on full dataset
        if self.best_model_name == 'Ridge':
            self.scaler = StandardScaler()
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X),
                columns=X.columns,
                index=X.index
            )
            self.best_model = Ridge(alpha=1.0, random_state=42)
            self.best_model.fit(X_scaled, y)
        else:
            self.best_model = self.models[self.best_model_name]
            self.best_model.fit(X, y)
        
        # Store results for analysis
        self.cv_results = results
        
        return self
    
    def predict(self, X):
        """
        Make predictions using the best model.
        
        Args:
            X (pd.DataFrame): Features
            
        Returns:
            np.ndarray: Predictions
        """
        if self.best_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self.best_model_name == 'Ridge' and self.scaler is not None:
            X_scaled = pd.DataFrame(
                self.scaler.transform(X),
                columns=X.columns,
                index=X.index
            )
            return self.best_model.predict(X_scaled)
        else:
            return self.best_model.predict(X)
    
    def predict_with_intervals(self, X, y=None, alpha=0.05):
        """
        Generate conformal prediction intervals with valid coverage.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series, optional): True targets for coverage calculation
            alpha (float): Significance level (default: 0.05 for 95% CI)
            
        Returns:
            tuple: (predictions, lower_bounds, upper_bounds)
        """
        if self.best_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        print("Generating conformal prediction intervals...")
        
        # Get residuals from cross-validation
        cv_result = self.cv_results[self.best_model_name]
        residuals = np.abs(cv_result['actuals'] - cv_result['predictions'])
        
        # Compute quantile for desired coverage
        n = len(residuals)
        q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        quantile = np.quantile(residuals, q_level)
        
        # Generate predictions with intervals
        predictions = self.predict(X)
        lower_bounds = predictions - quantile
        upper_bounds = predictions + quantile
        
        print(f"Conformal prediction quantile: {quantile:.4f}")
        print(f"Target coverage: {(1-alpha)*100:.1f}%")
        print(f"Q-level used: {q_level:.4f}")
        
        # Calculate actual coverage if true targets provided
        if y is not None:
            coverage = np.mean((y.values >= lower_bounds) & (y.values <= upper_bounds))
            print(f"Actual coverage: {coverage*100:.1f}%")
        
        return predictions, lower_bounds, upper_bounds
    
    def get_feature_importance(self):
        """
        Get feature importance from the best model (if tree-based).
        
        Returns:
            pd.DataFrame: Feature importance ranking
        """
        if self.best_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'Feature': self.feature_columns,
                'Importance': self.best_model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            print(f"\n{self.best_model_name} - Top 10 Feature Importances:")
            print(importance_df.head(10).round(4))
            
            return importance_df
        else:
            print(f"Feature importance not available for {self.best_model_name}")
            return None
    
    def external_validation(self, X_train, y_train, X_test, y_test):
        """
        Perform external validation on held-out data.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training targets
            X_test (pd.DataFrame): Test features  
            y_test (pd.Series): Test targets
            
        Returns:
            dict: External validation metrics
        """
        print("Performing external validation...")
        
        # Train on training set
        if self.best_model_name == 'Ridge':
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = Ridge(alpha=1.0, random_state=42)
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
        else:
            model = self.models[self.best_model_name]
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        
        print(f"External Validation Results:")
        print(f"MAE: {mae:.6f}")
        print(f"R²: {r2:.6f}")
        print(f"RMSE: {rmse:.6f}")
        
        return {
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'predictions': predictions,
            'actuals': y_test.values
        }
    
    def summary(self):
        """Print model summary and performance."""
        print("\n" + "="*60)
        print("MODEL SUMMARY")
        print("="*60)
        print(f"Decision Time: t={self.decision_days} days")
        print(f"Prediction Horizon: H={self.horizon_days} days")
        print(f"Target: ROI at {self.horizon_days} days")
        print(f"Best Model: {self.best_model_name}")
        
        if self.cv_results:
            best_result = self.cv_results[self.best_model_name]
            print(f"Cross-Validation MAE: {best_result['mae']:.6f}")
            print(f"Cross-Validation R²: {best_result['r2']:.6f}")
        
        print(f"Approach: Direct cohort-level modeling")
        print(f"Validation: Leave-One-Out CV (appropriate for small sample size)")
        print(f"Uncertainty: Conformal prediction intervals")


def main():
    """
    Main execution function demonstrating the modeling workflow.
    """
    # Initialize predictor
    predictor = CohortROIPredictor(decision_days=30, horizon_days=180)
    
    # Load data
    X, y = predictor.load_data('cohort_features_and_target.csv')
    
    # Fit models and select best
    predictor.fit(X, y)
    
    # Generate predictions with confidence intervals
    predictions, ci_lower, ci_upper = predictor.predict_with_intervals(X, y)
    
    # Show feature importance
    predictor.get_feature_importance()
    
    # Print summary
    predictor.summary()
    
if __name__ == "__main__":
    main()
