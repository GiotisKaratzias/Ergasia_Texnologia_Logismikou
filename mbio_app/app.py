import streamlit as st
import pandas as pd
import numpy as np

from pipelines import (
    train_classifier,
    run_kmeans,
    run_agglomerative,
    infer_target_column,
    prepare_features,
    align_xy,
    plot_confusion_matrix,
    plot_roc_curve,
    make_demo_expression,
    impute_missing,   # <-- για NaN imputation
)

st.set_page_config(page_title="mbio_app", layout="wide")
st.title("mbio_app")

tab_data, tab_model = st.tabs(["Δεδομένα και QC", "Μοντελοποίηση"])

# -------------------------
# Δεδομένα και QC
# -------------------------
with tab_data:
    st.subheader("Φόρτωση δεδομένων")

    # Auto-demo data για να ανοίγει και να τρέχει αμέσως
    use_demo = st.toggle(
        "Χρήση ενδεικτικών (demo) δεδομένων γονιδιακής έκφρασης",
        value=True,
        help="Ανέβασε CSV για δικά σου δεδομένα ή χρησιμοποίησε demo για άμεση εκτέλεση."
    )

    data_file = st.file_uploader("CSV (samples × features).", type=["csv"])
    labels_file = st.file_uploader("Προαιρετικά: CSV με labels (δύο στήλες: id, target).", type=["csv"])

    df = None
    y = None

    if data_file is not None:
        use_demo = False
        df = pd.read_csv(data_file)
    elif use_demo:
        df = make_demo_expression()
        st.caption("Φορτώθηκαν αυτόματα ενδεικτικά δεδομένα (200 δείγματα × 1000 γονίδια).")

    if df is not None:
        st.write("Πρώτες 10 γραμμές:")
        st.dataframe(df.head(10), use_container_width=True)

        # Επιλογή index στήλης
        id_candidates = ["sample_id"] + [c for c in df.columns if c.lower() in ("id","sample_id","sample")]
        id_candidates = list(dict.fromkeys(id_candidates))
        id_default = id_candidates[0] if id_candidates and id_candidates[0] in df.columns else "<κανένα>"
        id_col = st.selectbox(
            "Στήλη-κλειδί για sample id (προαιρετικά):",
            options=["<κανένα>"] + list(df.columns),
            index=(list(df.columns).index(id_default) + 1) if id_default in df.columns else 0
        )
        if id_col != "<κανένα>":
            df = df.set_index(id_col)

        # Labels από ξεχωριστό αρχείο ή από τον ίδιο πίνακα
        if labels_file is not None:
            ydf = pd.read_csv(labels_file)
            st.write("Labels preview:")
            st.dataframe(ydf.head(10), use_container_width=True)

            y_id_col_default = "sample_id" if "sample_id" in ydf.columns else ydf.columns[0]
            y_id_col = st.selectbox("Στήλη id στα labels:", options=list(ydf.columns),
                                    index=list(ydf.columns).index(y_id_col_default))

            infer_col = infer_target_column(ydf) or (ydf.columns[1] if ydf.shape[1] > 1 else ydf.columns[0])
            candidate_targets = [c for c in ydf.columns if c != y_id_col]
            y_target_col = st.selectbox(
                "Στήλη-στόχος (target):",
                options=candidate_targets,
                index=candidate_targets.index(infer_col) if infer_col in candidate_targets else 0
            )

            y = ydf.set_index(y_id_col)[y_target_col]
            if df is not None and df.index.is_unique:
                y = y.reindex(df.index)
        else:
            st.info("Δεν δόθηκε ξεχωριστό labels CSV. Μπορείς να επιλέξεις target από τον ίδιο πίνακα.")
            guess = infer_target_column(df)
            target_col = st.selectbox(
                "Στήλη-στόχος (target) από το ίδιο CSV:",
                options=["<καμία>"] + list(df.columns),
                index=(list(df.columns).index(guess) + 1) if guess and guess in df.columns else 0
            )
            if target_col != "<καμία>":
                y = df[target_col]
                df = df.drop(columns=[target_col])

        # QC / Καθάρισμα
        st.subheader("QC / Καθάρισμα")
        drop_na_rows = st.checkbox("Αφαίρεση γραμμών με όλες τις τιμές NaN στα features", value=True)

        # Επιλογή χαρακτηριστικών
        st.subheader("Επιλογή χαρακτηριστικών")
        exclude_cols = []
        X_all = prepare_features(df, exclude=exclude_cols)

        if drop_na_rows:
            before = len(X_all)
            X_all = X_all.dropna(axis=0, how="all")
            after = len(X_all)
            if before != after:
                st.write(f"Αφαιρέθηκαν {before - after} γραμμές με all-NaN.")

        numeric_cols = X_all.columns.tolist()
        selected_feats = st.multiselect(
            "Διάλεξε features (αν κενό => όλα τα αριθμητικά):",
            options=numeric_cols,
            default=numeric_cols
        )
        Xsel = X_all[selected_feats] if selected_feats else X_all

        # Συγχρονισμός Xsel ~ y
        if y is not None:
            y = pd.Series(y)
            Xsel, y = align_xy(Xsel, y, drop_nan_in_y=True, allow_positional_truncate=True)

        # ---- Αντιμετώπιση NaN (imputation) ----
        impute_opt = st.selectbox(
            "Αντιμετώπιση NaN (imputation)",
            ["median", "mean", "most_frequent", "constant", "χωρίς (θα αποτύχουν κάποια μοντέλα)"],
            index=0
        )
        const_value = None
        if impute_opt == "constant":
            const_value = st.number_input("Σταθερή τιμή για NaN", value=0.0)

        nan_total = int(Xsel.isna().sum().sum())
        nan_block = False
        if nan_total > 0:
            if impute_opt == "χωρίς (θα αποτύχουν κάποια μοντέλα)":
                st.error(f"Βρέθηκαν {nan_total} NaN. Επίλεξε μέθοδο αντικατάστασης ή χρησιμοποίησε μοντέλο που δέχεται NaN (π.χ. HistGradientBoosting).")
                nan_block = True
            else:
                Xsel = impute_missing(Xsel, strategy=impute_opt, fill_value=const_value)
                st.success(f"Αντικαταστάθηκαν {nan_total} NaN με στρατηγική '{impute_opt}'.")

        st.session_state["nan_block"] = nan_block
        st.write("Σχήμα Xsel:", Xsel.shape)
        if y is not None:
            st.write("Μήκος y:", len(y))

        st.session_state["Xsel"] = Xsel
        st.session_state["y"] = y

        def _counts_table(labels: np.ndarray) -> pd.DataFrame:
            """Επιστρέφει DataFrame με την κατανομή των labels (cluster, count)."""
            uniq, cnts = np.unique(labels, return_counts=True)
            dfc = pd.DataFrame({
             "cluster": uniq.astype(int),
            "count": cnts.astype(int)
            }).sort_values("cluster", ignore_index=True)
            return dfc
    
        # Προαιρετικό clustering
        with st.expander("Clustering (προαιρετικά)"):
            k = st.slider("Αριθμός clusters (k)", 2, 10, 2)
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Τρέξε KMeans"):
                    _, lab = run_kmeans(Xsel, n_clusters=k)
                    st.write("Κατανομή labels (KMeans):")
                    st.dataframe(_counts_table(lab), use_container_width=True)
                    # Προαιρετικά και ένα bar chart:
                    st.bar_chart(_counts_table(lab).set_index("cluster"))
            with c2:
                if st.button("Τρέξε Agglomerative"):
                    _, lab = run_agglomerative(Xsel, n_clusters=k)
                    st.write("Κατανομή labels (Agglomerative):")
                    st.dataframe(_counts_table(lab), use_container_width=True)
                    # Προαιρετικά και ένα bar chart:
                    st.bar_chart(_counts_table(lab).set_index("cluster"))

    else:
        st.info("Φόρτωσε CSV ή άφησε ενεργό το demo toggle για να συνεχίσεις.")

# -------------------------
# Μοντελοποίηση
# -------------------------
with tab_model:
    st.subheader("Εκπαίδευση ταξινομητή")

    if "Xsel" not in st.session_state or st.session_state["Xsel"] is None:
        st.warning("Πήγαινε πρώτα στο tab 'Δεδομένα και QC' για να ετοιμάσεις τα δεδομένα.")
    else:
        Xsel = st.session_state["Xsel"]
        y = st.session_state.get("y", None)
        nan_block = st.session_state.get("nan_block", False)

        if y is None:
            st.error("Δεν έχουν δοθεί labels (y). Φόρτωσε/όρισε target στο tab 'Δεδομένα και QC'.")
        else:
            clf_name = st.selectbox(
                "Μοντέλο",
                options=["logreg", "rf", "gb", "svc", "hgb"],  # με HGB που δέχεται NaN
                format_func=lambda x: {
                    "logreg": "Logistic Regression",
                    "rf": "Random Forest",
                    "gb": "Gradient Boosting",
                    "svc": "SVC",
                    "hgb": "HistGradientBoosting (δέχεται NaN)",
                }.get(x, x),
                index=0,
            )

            params = {}
            col1, col2 = st.columns(2)
            with col1:
                test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
                seed = st.number_input("Random seed", value=42, step=1)
            with col2:
                if clf_name == "rf":
                    params["n_estimators"] = st.slider("n_estimators (RF)", 100, 1000, 300, 50)
                if clf_name == "svc":
                    params["C"] = st.number_input("C (SVC)", value=1.0, step=0.1)
                    params["kernel"] = st.selectbox("kernel (SVC)", options=["rbf", "linear", "poly", "sigmoid"], index=0)
                    params["probability"] = True
                if clf_name == "hgb":
                    params["learning_rate"] = st.number_input("learning_rate (HGB)", value=0.1, step=0.01)
                    params["max_depth"] = st.slider("max_depth (HGB)", 2, 16, 6)
                    params["max_iter"] = st.slider("max_iter (HGB)", 50, 500, 200, 10)

            if st.button("Train"):
                # Μπλοκάρουμε training για μοντέλα που δεν δέχονται NaN αν ο χρήστης επέλεξε "χωρίς" imputation
                if nan_block and clf_name != "hgb":
                    st.error("Υπάρχουν NaN και επέλεξες 'χωρίς' imputation. Επίλεξε imputation στο tab Δεδομένα ή χρησιμοποίησε το μοντέλο 'HistGradientBoosting'.")
                else:
                    try:
                        model, metrics, eval_pack = train_classifier(
                            Xsel, y, clf_name, params, test_size=float(test_size), seed=int(seed)
                        )

                        st.success("Εκπαίδευση ολοκληρώθηκε.")
                        st.write("**Metrics:**")
                        st.json({k: (None if v is None else round(v, 4) if isinstance(v, float) else v)
                                 for k, v in metrics.items()})

                        plot_confusion_matrix(
                            eval_pack.conf_mat,
                            class_names=[str(c) for c in eval_pack.labels_],
                            title="Confusion Matrix (Test Set)"
                        )

                        if metrics.get("roc_auc") is not None and eval_pack.y_proba is not None:
                            y_bin = (eval_pack.y_test == eval_pack.pos_label).astype(int)
                            scores = eval_pack.y_proba.ravel()
                            plot_roc_curve(y_bin, scores, title=f"ROC Curve (pos_label={eval_pack.pos_label})")
                        else:
                            st.info("ROC Curve δεν είναι διαθέσιμη (ίσως μοντέλο χωρίς probabilities ή μονόκλαση test).")

                    except Exception as e:
                        st.exception(e)