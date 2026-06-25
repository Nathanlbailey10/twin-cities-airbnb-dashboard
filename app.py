import streamlit as st
import pandas as pd
import altair as alt


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------

st.set_page_config(
    page_title="Twin Cities Airbnb Dashboard",
    layout="wide"
)

alt.data_transformers.disable_max_rows()

st.title("Twin Cities Airbnb Dashboard")

st.write(
    "This dashboard builds on my previous exploratory analysis of the Inside Airbnb "
    "Twin Cities dataset. It focuses on where listings are concentrated, how review "
    "profiles differ by room type, and whether location scores are related to value scores."
)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("listings.csv")


df = load_data()
df.columns = df.columns.str.strip()


# ---------------------------------------------------------
# Column setup
# ---------------------------------------------------------

area_col = "neighbourhood_cleansed"
room_col = "room_type"

review_cols = [
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value"
]

required_cols = [area_col, room_col] + review_cols

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    st.error("Your dataset is missing columns needed for this dashboard.")
    st.write("Missing columns:")
    st.write(missing_cols)
    st.write("Available columns:")
    st.write(list(df.columns))
    st.stop()


# ---------------------------------------------------------
# Clean data
# ---------------------------------------------------------

def clean_text_series(series):
    return (
        series
        .astype(str)
        .str.strip()
        .replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})
    )


df[area_col] = clean_text_series(df[area_col])
df[room_col] = clean_text_series(df[room_col])

for col in review_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if "number_of_reviews" in df.columns:
    df["number_of_reviews"] = pd.to_numeric(df["number_of_reviews"], errors="coerce")
else:
    df["number_of_reviews"] = 0

df = df.dropna(subset=[area_col, room_col])


# ---------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------

st.sidebar.header("Filters")

areas = sorted(df[area_col].dropna().unique())
room_types = sorted(df[room_col].dropna().unique())

selected_areas = st.sidebar.multiselect(
    "County / area",
    options=areas,
    default=areas
)

selected_room_types = st.sidebar.multiselect(
    "Room type",
    options=room_types,
    default=room_types
)

max_reviews = int(df["number_of_reviews"].fillna(0).max())

minimum_reviews = st.sidebar.slider(
    "Minimum number of reviews",
    min_value=0,
    max_value=max_reviews,
    value=0
)

filtered_df = df[
    (df[area_col].isin(selected_areas)) &
    (df[room_col].isin(selected_room_types)) &
    (df["number_of_reviews"].fillna(0) >= minimum_reviews)
].copy()

if len(filtered_df) == 0:
    st.warning(
        "No listings match the current filters. Try selecting more areas, selecting more room types, "
        "or lowering the minimum number of reviews."
    )
    st.stop()


# ---------------------------------------------------------
# Overview metrics
# ---------------------------------------------------------

st.subheader("Overview")

metric_col1, metric_col2, metric_col3 = st.columns(3)

with metric_col1:
    st.metric("Listings", f"{len(filtered_df):,}")

with metric_col2:
    st.metric("County / Area Groups", filtered_df[area_col].nunique())

with metric_col3:
    st.metric("Room Types", filtered_df[room_col].nunique())


# ---------------------------------------------------------
# Chart 1: Listing concentration
# ---------------------------------------------------------

st.subheader("1. Listing Concentration by County / Area")

st.write(
    "This chart shows where Airbnb listings are concentrated across the Twin Cities area. "
    "Click a bar to filter the review profile and scatterplot below."
)

area_counts = (
    filtered_df
    .groupby(area_col, as_index=False)
    .size()
    .rename(columns={"size": "listing_count"})
    .sort_values("listing_count", ascending=False)
)

area_select = alt.selection_point(
    name="area_select",
    fields=[area_col]
)

area_chart = (
    alt.Chart(area_counts)
    .mark_bar()
    .encode(
        x=alt.X("listing_count:Q", title="Number of Listings"),
        y=alt.Y(f"{area_col}:N", sort="-x", title="County / Area"),
        opacity=alt.condition(area_select, alt.value(1), alt.value(0.35)),
        tooltip=[
            alt.Tooltip(f"{area_col}:N", title="County / Area"),
            alt.Tooltip("listing_count:Q", title="Number of Listings")
        ]
    )
    .add_params(area_select)
    .properties(height=320)
)

event = st.altair_chart(
    area_chart,
    width="stretch",
    on_select="rerun",
    key="area_chart"
)


# ---------------------------------------------------------
# Read selected county / area from chart
# ---------------------------------------------------------

selected_from_chart = []

try:
    raw_selection = event.selection.get("area_select", [])
except Exception:
    raw_selection = []

if isinstance(raw_selection, list):
    for item in raw_selection:
        if isinstance(item, dict) and area_col in item:
            selected_from_chart.append(item[area_col])

if isinstance(raw_selection, dict):
    if area_col in raw_selection:
        selected_value = raw_selection[area_col]
        if isinstance(selected_value, list):
            selected_from_chart.extend(selected_value)
        else:
            selected_from_chart.append(selected_value)

if selected_from_chart:
    chart_df = filtered_df[filtered_df[area_col].isin(selected_from_chart)].copy()
    st.info(f"Charts below are filtered to: {', '.join(selected_from_chart)}")
else:
    chart_df = filtered_df.copy()
    st.caption("No county / area selected. Charts below show all currently filtered listings.")


# ---------------------------------------------------------
# Chart 2: Review profile by room type
# ---------------------------------------------------------

st.subheader("2. Review Profiles by Room Type")

st.write(
    "This chart compares average review scores by room type across six review dimensions. "
    "It is based on the same idea as my exploratory line chart."
)

review_profile = (
    chart_df
    .groupby(room_col)[review_cols]
    .mean()
    .reset_index()
)

review_profile_long = review_profile.melt(
    id_vars=room_col,
    value_vars=review_cols,
    var_name="review_dimension",
    value_name="average_score"
)

review_label_map = {
    "review_scores_accuracy": "Accuracy",
    "review_scores_cleanliness": "Cleanliness",
    "review_scores_checkin": "Check-in",
    "review_scores_communication": "Communication",
    "review_scores_location": "Location",
    "review_scores_value": "Value"
}

review_order = [
    "Accuracy",
    "Cleanliness",
    "Check-in",
    "Communication",
    "Location",
    "Value"
]

review_profile_long["review_dimension"] = review_profile_long["review_dimension"].map(review_label_map)
review_profile_long = review_profile_long.dropna(subset=["average_score"])

if len(review_profile_long) == 0:
    st.warning("No review profile data are available for the current filters.")
else:
    review_profile_chart = (
        alt.Chart(review_profile_long)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "review_dimension:N",
                title="Review Dimension",
                sort=review_order
            ),
            y=alt.Y(
                "average_score:Q",
                title="Average Review Score",
                scale=alt.Scale(zero=False)
            ),
            color=alt.Color(f"{room_col}:N", title="Room Type"),
            tooltip=[
                alt.Tooltip(f"{room_col}:N", title="Room Type"),
                alt.Tooltip("review_dimension:N", title="Review Dimension"),
                alt.Tooltip("average_score:Q", title="Average Score", format=".2f")
            ]
        )
        .properties(height=380)
    )

    st.altair_chart(review_profile_chart, width="stretch")


# ---------------------------------------------------------
# Chart 3: Location score vs. value score
# ---------------------------------------------------------

st.subheader("3. Location Score vs. Value Score")

st.write(
    "This scatterplot shows the relationship between location scores and value scores. "
    "Because both scores are bounded and many listings cluster near 5.0, this chart is "
    "most useful for showing clustering and possible outliers."
)

scatter_df = chart_df.dropna(
    subset=["review_scores_location", "review_scores_value"]
).copy()

if len(scatter_df) == 0:
    st.warning("No location/value score data are available for the current filters.")
else:
    scatter_chart = (
        alt.Chart(scatter_df)
        .mark_circle(size=55, opacity=0.55)
        .encode(
            x=alt.X(
                "review_scores_location:Q",
                title="Location Score",
                scale=alt.Scale(zero=False)
            ),
            y=alt.Y(
                "review_scores_value:Q",
                title="Value Score",
                scale=alt.Scale(zero=False)
            ),
            color=alt.Color(f"{room_col}:N", title="Room Type"),
            tooltip=[
                alt.Tooltip(f"{area_col}:N", title="County / Area"),
                alt.Tooltip(f"{room_col}:N", title="Room Type"),
                alt.Tooltip("review_scores_location:Q", title="Location Score", format=".2f"),
                alt.Tooltip("review_scores_value:Q", title="Value Score", format=".2f"),
                alt.Tooltip("number_of_reviews:Q", title="Number of Reviews")
            ]
        )
        .interactive()
        .properties(height=420)
    )

    st.altair_chart(scatter_chart, width="stretch")


# ---------------------------------------------------------
# Interpretation notes
# ---------------------------------------------------------

st.subheader("Interpretation Notes")

st.write(
    "This dashboard keeps the same structure as my exploratory analysis, but adds interactivity. "
    "The sidebar filters let users narrow the data by county / area, room type, and review count. "
    "The bar chart also coordinates with the other charts: selecting a county or area updates the "
    "review profile and the location-value scatterplot below."
)