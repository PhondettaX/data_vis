import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import squarify
from scipy.cluster.hierarchy import linkage, dendrogram


st.set_page_config(page_title="Data Analyzer & Visualizer", layout="centered")
st.title("Data Analyzer & Visualizer")
st.write(
    "Welcome! Upload a CSV or Excel (.xlsx) file below to inspect your data, select attributes, "
    "and generate visualizations."
)

st.divider()

@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

@st.fragment
def render_visualization(df_sliced, selected_vars, num_cols, cat_cols, recs, num_rows):
    chosen_viz = st.radio(
        "Choose a visualization method to render:",
        options=recs,
        horizontal=True
    )

    plot_df = df_sliced[selected_vars].dropna()

    if plot_df.empty:
        st.warning(
            "No valid data available to plot for the selected attributes and row count "
            "(one or more selected columns contain only empty/NaN values)."
        )
        return

    sns.set_theme(style="whitegrid")

    if chosen_viz == "Pairplot":
        g = sns.pairplot(plot_df[num_cols])
        st.pyplot(g.fig)

    elif chosen_viz == "Pairplot (Colored by Category)":
        g = sns.pairplot(plot_df[num_cols + [cat_cols[0]]], hue=cat_cols[0])
        st.pyplot(g.fig)

    elif chosen_viz == "Faceted Countplot":
        g = sns.catplot(data=plot_df, x=cat_cols[0], hue=cat_cols[1], col=cat_cols[2], kind="count")
        st.pyplot(g.fig)

    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        render_fig = True

        if chosen_viz == "Histogram":
            sns.histplot(data=plot_df, x=num_cols[0], kde=False, ax=ax)

        elif chosen_viz == "Density Plot":
            sns.kdeplot(data=plot_df, x=num_cols[0], fill=True, ax=ax)

        elif chosen_viz == "Barplot":
            sns.countplot(data=plot_df, x=cat_cols[0], ax=ax)
            plt.xticks(rotation=45)

        elif chosen_viz == "Doughnut Chart":
            counts = plot_df[cat_cols[0]].value_counts()
            colors = sns.color_palette("pastel", len(counts))
            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=colors,
                wedgeprops={"width": 0.4, "edgecolor": "white"}
            )
            ax.axis("equal")

        elif chosen_viz == "Scatter Plot":
            sns.scatterplot(data=plot_df, x=num_cols[0], y=num_cols[1], ax=ax)

        elif chosen_viz == "2D Density Plot":
            sns.kdeplot(data=plot_df, x=num_cols[0], y=num_cols[1], fill=True, ax=ax)

        elif chosen_viz == "Grouped Barplot":
            sns.countplot(data=plot_df, x=cat_cols[0], hue=cat_cols[1], ax=ax)
            plt.xticks(rotation=45)

        elif chosen_viz in ["Heatmap", "Heatmap (First 2 Attributes)"]:
            ct = pd.crosstab(plot_df[cat_cols[0]], plot_df[cat_cols[1]])
            sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)

        elif chosen_viz == "Boxplot":
            sns.boxplot(data=plot_df, x=cat_cols[0], y=num_cols[0], ax=ax)
            plt.xticks(rotation=45)

        elif chosen_viz == "Treemap":
            treemap_data = plot_df.groupby(cat_cols[0])[num_cols[0]].sum()
            treemap_data = treemap_data[treemap_data > 0]
            if treemap_data.empty:
                st.warning("Treemap requires positive numerical values. No positive sums found for the selected data.")
                render_fig = False
            else:
                colors = sns.color_palette("pastel", len(treemap_data))
                labels = [f"{k}\n({v:,.2f})" for k, v in treemap_data.items()]
                squarify.plot(
                    sizes=treemap_data.values,
                    label=labels,
                    color=colors,
                    alpha=0.50,
                    ax=ax
                )
                ax.axis("off")

        elif chosen_viz == "Correlogram (Heatmap)":
            sns.heatmap(plot_df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)

        elif chosen_viz == "Dendrogram":
            if len(plot_df) < 2:
                st.warning("Dendrogram requires at least 2 valid rows to compute clusters.")
                render_fig = False
            else:
                Z = linkage(plot_df[num_cols], method="ward")
                dendrogram(
                    Z,
                    labels=plot_df[cat_cols[0]].astype(str).tolist(),
                    leaf_rotation=90,
                    leaf_font_size=8,
                    ax=ax
                )
                ax.set_xlabel(cat_cols[0])
                ax.set_ylabel("Euclidean Distance")

        elif chosen_viz == "Grouped Boxplot":
            sns.boxplot(data=plot_df, x=cat_cols[0], y=num_cols[0], hue=cat_cols[1], ax=ax)
            plt.xticks(rotation=45)

        elif chosen_viz == "Grouped Violin Plot":
            sns.violinplot(data=plot_df, x=cat_cols[0], y=num_cols[0], hue=cat_cols[1], ax=ax)
            plt.xticks(rotation=45)

        if render_fig:
            ax.set_title(f"{chosen_viz} (First {num_rows} rows): {', '.join(selected_vars)}")
            st.pyplot(fig)


# File Uploader (CSV and XLSX)
uploaded_file = st.file_uploader("Upload your dataset (CSV or XLSX)", type=["csv", "xlsx"])

if uploaded_file is not None:
    df = load_data(uploaded_file)
    attributes = df.columns.tolist()

    # Helper functions for data type detection and label formatting
    def get_var_type(col_name):
        return "Numerical" if pd.api.types.is_numeric_dtype(df[col_name]) else "Categorical"

    def format_attr(col_name):
        return f"{col_name} ({get_var_type(col_name)})"

    # Row Slider & Attribute Multiselect for DataFrame Preview
    st.subheader("1. Filter & Preview Dataset")

    if len(df) > 5:
        num_rows = st.slider(
            "Select number of rows to display and visualize:",
            min_value=5,
            max_value=len(df),
            value=min(10, len(df))
        )
    else:
        num_rows = len(df)
        st.info(f"Dataset has {len(df)} rows. Showing all rows.")

    display_attrs = st.multiselect(
        "Select attributes to display in the DataFrame:",
        options=attributes,
        default=[],
        format_func=format_attr
    )

    if len(display_attrs) == 0:
        st.info("No attributes selected. Choose at least one attribute above to display rows and enable analysis.")
    else:
        st.dataframe(df[display_attrs].head(num_rows))
        df_sliced = df.head(num_rows)

        st.divider()

        # Choose Analysis Type (dynamically activated based on selected attributes)
        st.subheader("2. Choose Analysis Type")

        if len(display_attrs) == 1:
            available_analyses = ["Single Variable"]
        elif len(display_attrs) == 2:
            available_analyses = ["Single Variable", "Bi-Variable"]
        else:
            available_analyses = ["Single Variable", "Bi-Variable", "Multi-Variable"]

        analysis_type = st.radio(
            "How many variables do you want to analyze?",
            options=available_analyses,
            horizontal=True
        )

        selected_vars = []

        if analysis_type == "Single Variable":
            var = st.selectbox(
                "Select 1 attribute:",
                options=display_attrs,
                format_func=format_attr
            )
            selected_vars = [var]

        elif analysis_type == "Bi-Variable":
            selected_vars = st.multiselect(
                "Select 2 attributes:",
                options=display_attrs,
                default=display_attrs[:2],
                max_selections=2,
                format_func=format_attr
            )

        elif analysis_type == "Multi-Variable":
            selected_vars = st.multiselect(
                "Select 3 or more attributes:",
                options=display_attrs,
                default=display_attrs,
                format_func=format_attr
            )

        # Data Types, Recommendations & Visualization
        st.divider()
        st.subheader("3. Data Types & Visualization")

        valid_selection = (
            (analysis_type == "Single Variable" and len(selected_vars) == 1) or
            (analysis_type == "Bi-Variable" and len(selected_vars) == 2) or
            (analysis_type == "Multi-Variable" and len(selected_vars) >= 3)
        )

        if valid_selection:
            var_types = {var: get_var_type(var) for var in selected_vars}
            for var, v_type in var_types.items():
                st.write(f"- **{var}**: `{v_type}`")

            num_cols = [v for v, t in var_types.items() if t == "Numerical"]
            cat_cols = [v for v, t in var_types.items() if t == "Categorical"]

            # Determine the 2 suitable visualization options
            if analysis_type == "Single Variable":
                if len(num_cols) == 1:
                    recs = ["Histogram", "Density Plot"]
                else:
                    recs = ["Barplot", "Doughnut Chart"]

            elif analysis_type == "Bi-Variable":
                if len(num_cols) == 2:
                    recs = ["Scatter Plot", "2D Density Plot"]
                elif len(cat_cols) == 2:
                    recs = ["Grouped Barplot", "Heatmap"]
                else:
                    recs = ["Boxplot", "Treemap"]

            elif analysis_type == "Multi-Variable":
                if len(cat_cols) == 0:
                    recs = ["Correlogram (Heatmap)", "Pairplot"]
                elif len(num_cols) == 0:
                    recs = ["Faceted Countplot", "Heatmap (First 2 Attributes)"]
                elif len(num_cols) >= 2:
                    recs = ["Dendrogram", "Pairplot (Colored by Category)"]
                else:
                    recs = ["Grouped Boxplot", "Grouped Violin Plot"]
                    
            # Render the visualization based on the selected variables and recommendations
            render_visualization(df_sliced, selected_vars, num_cols, cat_cols, recs, num_rows)

        else:
            if analysis_type == "Bi-Variable":
                st.warning("Please select exactly 2 attributes to see recommendations and charts.")
            elif analysis_type == "Multi-Variable":
                st.warning("Please select at least 3 attributes to see recommendations and charts.")