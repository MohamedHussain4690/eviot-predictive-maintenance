    def _compute_shap_drivers(self, input_df: pd.DataFrame, failure_prob: float) -> list[ShapDriver]:
        """Compute top 3 risk drivers using SHAP with unscaled raw feature values."""
        drivers = []
        try:
            preprocessor = self.failure_clf.named_steps.get('preprocessor')
            physics_transformer = preprocessor.named_steps.get('physics') if preprocessor else None

            # Compute full raw + engineered feature dataframe for unscaled lookup
            if physics_transformer is not None:
                full_features_df = physics_transformer.transform(input_df)
            else:
                full_features_df = input_df

            if preprocessor is not None:
                transformed_x = preprocessor.transform(input_df)
            else:
                transformed_x = input_df.values

            if self.explainer is not None:
                shap_values = self.explainer.shap_values(transformed_x)
                if isinstance(shap_values, list):
                    shap_vals = shap_values[1][0]
                elif len(shap_values.shape) > 1:
                    shap_vals = shap_values[0]
                else:
                    shap_vals = shap_values

                feature_names = RAW_FEATURE_COLS + [
                    'thermal_delta_c', 'cycle_soh_degradation_ratio', 'mechanical_power_kw',
                    'torque_rpm_stress_index', 'wear_velocity_per_1k_km', 'vibration_zscore'
                ]

                impacts = []
                for idx, feat_name in enumerate(feature_names[:len(shap_vals)]):
                    # Unscaled feature value lookup
                    if feat_name in full_features_df.columns:
                        val = float(full_features_df.iloc[0][feat_name])
                    elif feat_name in input_df.columns:
                        val = float(input_df.iloc[0][feat_name])
                    else:
                        val = float(transformed_x[0][idx] if idx < len(transformed_x[0]) else 0.0)

                    imp = float(shap_vals[idx])
                    direction = "increases_risk" if imp > 0 else "decreases_risk"
                    impacts.append((feat_name, val, abs(imp), imp, direction))

                impacts.sort(key=lambda x: x[2], reverse=True)
                for feat_name, val, _, imp, direction in impacts[:3]:
                    drivers.append(ShapDriver(
                        feature=feat_name,
                        value=round(val, 2),
                        impact=round(abs(imp), 3),
                        direction=direction
                    ))
                return drivers
        except Exception as e:
            print(f"[Predictor Warning] SHAP computation error: {e}")

        # Heuristic fallback
        row = input_df.iloc[0]
        soh = row.get('battery_soh_pct', 90.0)
        temp = row.get('cell_temp_c', 35.0)
        vib = row.get('vibration_rms_mms', 2.0)

        drivers = [
            ShapDriver(feature="cell_temp_c", value=round(float(temp), 1), impact=0.35, direction="increases_risk" if temp > 50 else "decreases_risk"),
            ShapDriver(feature="battery_soh_pct", value=round(float(soh), 1), impact=0.28, direction="increases_risk" if soh < 80 else "decreases_risk"),
            ShapDriver(feature="vibration_rms_mms", value=round(float(vib), 1), impact=0.22, direction="increases_risk" if vib > 4.0 else "decreases_risk")
        ]
        return drivers
