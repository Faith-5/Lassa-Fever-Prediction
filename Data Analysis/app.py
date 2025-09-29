import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Lassa Fever Outbreak Prediction Dashboard",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 10px;
        margin: 10px 0;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 10px;
        margin: 10px 0;
    }
    .alert-low {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load data function with caching
@st.cache_data
def load_data():
    """Load all processed data files"""
    try:
        # Load main datasets
        master_df = pd.read_csv('master_df_with_features.csv')
        spatial_features = pd.read_csv('spatial_features.csv')
        weekly_aggregates = pd.read_csv('weekly_aggregates.csv')
        enhanced_risk = pd.read_csv('enhanced_risk_analysis.csv')
        
        # Try to load optional files
        try:
            hotspots = pd.read_csv('identified_hotspots.csv')
        except FileNotFoundError:
            hotspots = pd.DataFrame()
        
        try:
            predictions = pd.read_csv('future_predictions.csv')
        except FileNotFoundError:
            predictions = pd.DataFrame()
        
        try:
            with open('comprehensive_insights.json', 'r') as f:
                insights = json.load(f)
        except FileNotFoundError:
            insights = {}
        
        return master_df, spatial_features, weekly_aggregates, enhanced_risk, hotspots, predictions, insights
    
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None, None, None, {}

# Risk color mapping
def get_risk_color(risk_category):
    """Get color based on risk category"""
    color_map = {
        'Critical': '#8B0000',     # Dark Red
        'Very High': '#FF0000',    # Red
        'High': '#FF4500',         # Orange Red
        'Medium': '#FFA500',       # Orange
        'Low': '#32CD32',          # Lime Green
        'Unknown': '#808080'       # Gray
    }
    return color_map.get(risk_category, '#808080')

# Create interactive map
def create_risk_map(spatial_data):
    """Create folium map with risk visualization"""
    
    # Calculate center from actual data
    valid_coords = spatial_data.dropna(subset=['Latitude', 'Longitude'])
    
    if len(valid_coords) == 0:
        # Default to Ondo State center if no valid coordinates
        center_lat, center_lon = 7.25, 5.19
    else:
        center_lat = valid_coords['Latitude'].mean()
        center_lon = valid_coords['Longitude'].mean()
    
    # Create base map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=8,
        tiles='OpenStreetMap'
    )
    
    # Add risk points
    for idx, row in valid_coords.iterrows():
        # Determine popup content
        popup_html = f"""
        <div style="font-family: Arial; width: 200px;">
            <h4 style="margin: 0 0 10px 0; color: #333;">{row['LGA']}</h4>
            <table style="width: 100%; font-size: 12px;">
                <tr>
                    <td><b>Risk Category:</b></td>
                    <td>{row.get('Enhanced_Risk_Category', row.get('Risk_Category', 'Unknown'))}</td>
                </tr>
                <tr>
                    <td><b>Total Cases:</b></td>
                    <td>{int(row['Total_Positive'])}</td>
                </tr>
                <tr>
                    <td><b>Risk Score:</b></td>
                    <td>{row.get('Composite_Risk_Score', row.get('Risk_Score', 0)):.3f}</td>
                </tr>
                <tr>
                    <td><b>Positivity Rate:</b></td>
                    <td>{row['Positivity_Rate']:.1%}</td>
                </tr>
            </table>
        </div>
        """
        
        # Get risk category and color
        risk_cat = row.get('Enhanced_Risk_Category', row.get('Risk_Category', 'Unknown'))
        color = get_risk_color(risk_cat)
        
        # Calculate marker size based on cases
        radius = max(8, min(25, row['Total_Positive'] * 1.5))
        
        # Add marker
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=radius,
            popup=folium.Popup(popup_html, max_width=250),
            color='#333333',
            weight=2,
            fillColor=color,
            fillOpacity=0.8,
            tooltip=f"<b>{row['LGA']}</b><br>Risk: {risk_cat}"
        ).add_to(m)
    
    # Improved legend with better styling
    legend_html = """
    <div style="position: fixed; 
                bottom: 50px; 
                left: 50px; 
                width: 180px; 
                background-color: white; 
                border: 2px solid #333; 
                border-radius: 5px;
                z-index: 9999; 
                font-size: 13px; 
                padding: 12px;
                box-shadow: 2px 2px 6px rgba(0,0,0,0.3);">
        <p style="margin: 0 0 8px 0; font-weight: bold; color: #333; border-bottom: 2px solid #ddd; padding-bottom: 5px;">
            Risk Categories
        </p>
        <div style="margin: 5px 0;">
            <span style="display: inline-block; width: 15px; height: 15px; background-color: #8B0000; 
                         border: 1px solid #333; border-radius: 50%; margin-right: 8px;"></span>
            <span style="color: #333;">Critical</span>
        </div>
        <div style="margin: 5px 0;">
            <span style="display: inline-block; width: 15px; height: 15px; background-color: #FF0000; 
                         border: 1px solid #333; border-radius: 50%; margin-right: 8px;"></span>
            <span style="color: #333;">Very High</span>
        </div>
        <div style="margin: 5px 0;">
            <span style="display: inline-block; width: 15px; height: 15px; background-color: #FF4500; 
                         border: 1px solid #333; border-radius: 50%; margin-right: 8px;"></span>
            <span style="color: #333;">High</span>
        </div>
        <div style="margin: 5px 0;">
            <span style="display: inline-block; width: 15px; height: 15px; background-color: #FFA500; 
                         border: 1px solid #333; border-radius: 50%; margin-right: 8px;"></span>
            <span style="color: #333;">Medium</span>
        </div>
        <div style="margin: 5px 0;">
            <span style="display: inline-block; width: 15px; height: 15px; background-color: #32CD32; 
                         border: 1px solid #333; border-radius: 50%; margin-right: 8px;"></span>
            <span style="color: #333;">Low</span>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return m

# Main dashboard function
def main():
    # Header
    st.markdown('<h1 class="main-header">🦠 Lassa Fever Outbreak Prediction Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("**Ondo State, Nigeria - Public Health Decision Support System**")
    
    # Load data
    master_df, spatial_features, weekly_aggregates, enhanced_risk, hotspots, predictions, insights = load_data()
    
    if master_df is None:
        st.error("Failed to load data. Please ensure all data files are in the same directory.")
        return
    
    # Sidebar controls
    st.sidebar.title("📊 Dashboard Controls")
    
    # Date range filter (if we have date data)
    if 'Year' in master_df.columns:
        selected_years = sorted(master_df['Year'].unique())
        st.sidebar.markdown(f"**Data Coverage:** {selected_years[0]} - {selected_years[-1]}")
    else:
        selected_years = []
        st.sidebar.markdown("**Data Coverage:** 2020 - 2024")
    
    # LGA filter
    if 'LGA' in master_df.columns:
        all_lgas = ['All'] + sorted(master_df['LGA'].unique().tolist())
        selected_lgas = st.sidebar.multiselect("Select LGAs", all_lgas, default=['All'])
    else:
        selected_lgas = ['All']
    
    # Risk level filter
    if not enhanced_risk.empty and 'Enhanced_Risk_Category' in enhanced_risk.columns:
        risk_levels = ['All'] + sorted(enhanced_risk['Enhanced_Risk_Category'].unique().tolist())
        selected_risk = st.sidebar.multiselect("Risk Levels", risk_levels, default=['All'])
    else:
        selected_risk = ['All']
    
    # Filter data based on selections
    filtered_spatial = enhanced_risk.copy()
    filtered_master = master_df.copy()
    
    if selected_years and 'Year' in filtered_master.columns:
        filtered_master = filtered_master[filtered_master['Year'].isin(selected_years)]
    
    if 'All' not in selected_lgas and selected_lgas:
        filtered_spatial = filtered_spatial[filtered_spatial['LGA'].isin(selected_lgas)]
        filtered_master = filtered_master[filtered_master['LGA'].isin(selected_lgas)]
    
    if 'All' not in selected_risk and selected_risk and 'Enhanced_Risk_Category' in filtered_spatial.columns:
        filtered_spatial = filtered_spatial[filtered_spatial['Enhanced_Risk_Category'].isin(selected_risk)]
    
    # Main dashboard layout
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🗺️ Risk Map", "📈 Trends", "🎯 Hotspots", "🔮 Predictions", "🛠️ Run Custom Pipeline"])
    
    with tab1:
        st.subheader("Geographic Risk Distribution")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_locations = len(filtered_spatial)
            st.metric("Total Locations", total_locations)
        
        with col2:
            if 'Enhanced_Risk_Category' in filtered_spatial.columns:
                high_risk = len(filtered_spatial[filtered_spatial['Enhanced_Risk_Category'].isin(['Critical', 'Very High'])])
            else:
                high_risk = 0
            st.metric("High Risk Areas", high_risk)
        
        with col3:
            total_cases = filtered_spatial['Total_Positive'].sum() if 'Total_Positive' in filtered_spatial.columns else 0
            st.metric("Total Cases", int(total_cases))
        
        with col4:
            if len(filtered_spatial) > 0 and 'Positivity_Rate' in filtered_spatial.columns:
                avg_positivity = filtered_spatial['Positivity_Rate'].mean() * 100
                st.metric("Avg Positivity Rate", f"{avg_positivity:.1f}%")
            else:
                st.metric("Avg Positivity Rate", "N/A")
        
        # Interactive map
        st.subheader("Interactive Risk Map")
        
        if not filtered_spatial.empty:
            # Check if we have valid coordinates
            valid_coords = filtered_spatial.dropna(subset=['Latitude', 'Longitude'])
            
            if len(valid_coords) > 0:
                try:
                    risk_map = create_risk_map(filtered_spatial)
                    st_folium(risk_map, width=1400, height=600, returned_objects=[])
                except Exception as e:
                    st.error(f"Error creating map: {e}")
                    st.info("Map display failed. Showing data table instead.")
                    st.dataframe(filtered_spatial[['LGA', 'Enhanced_Risk_Category', 'Total_Positive', 
                                                   'Latitude', 'Longitude']].head(20))
            else:
                st.warning("No valid geographic coordinates found in the data. Cannot display map.")
                st.info("This may be due to geocoding failures. Showing data table instead:")
                st.dataframe(filtered_spatial[['LGA', 'Enhanced_Risk_Category', 'Total_Positive']].head(20))
        else:
            st.warning("No data available for the selected filters.")
        
        # Risk distribution chart
        if 'Enhanced_Risk_Category' in filtered_spatial.columns:
            st.subheader("Risk Category Distribution")
            risk_counts = filtered_spatial['Enhanced_Risk_Category'].value_counts()
            
            fig = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title="Distribution of Risk Categories",
                color_discrete_map={
                    'Critical': '#8B0000',
                    'Very High': '#FF0000',
                    'High': '#FF4500',
                    'Medium': '#FFA500',
                    'Low': '#32CD32'
                }
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Temporal Trends Analysis")
        
        if not weekly_aggregates.empty:
            # Time series of cases
            time_series = weekly_aggregates.groupby(['Year', 'EpiWeek'])['Positive_Cases'].sum().reset_index()
            time_series['Date'] = time_series['Year'].astype(str) + '-W' + time_series['EpiWeek'].astype(str)
            
            fig = px.line(
                time_series,
                x='Date',
                y='Positive_Cases',
                title='Weekly Case Trends',
                labels={'Positive_Cases': 'Number of Cases', 'Date': 'Year-Week'}
            )
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
            
            # Monthly aggregation
            if 'Report_Month' in filtered_master.columns:
                monthly_data = filtered_master.groupby(['Year', 'Report_Month']).agg({
                    'Is_Positive': 'sum'
                }).reset_index()
                monthly_data['Month_Year'] = monthly_data['Year'].astype(str) + '-' + monthly_data['Report_Month'].astype(str).str.zfill(2)
                
                fig2 = px.bar(
                    monthly_data,
                    x='Month_Year',
                    y='Is_Positive',
                    title='Monthly Case Distribution',
                    labels={'Is_Positive': 'Number of Cases', 'Month_Year': 'Month-Year'}
                )
                fig2.update_layout(xaxis_tickangle=45)
                st.plotly_chart(fig2, use_container_width=True)
            
            # Top affected LGAs
            st.subheader("Most Affected Areas")
            lga_cases = weekly_aggregates.groupby('LGA')['Positive_Cases'].sum().nlargest(10)
            
            fig3 = px.bar(
                x=lga_cases.values,
                y=lga_cases.index,
                orientation='h',
                title='Top 10 LGAs by Total Cases',
                labels={'x': 'Total Cases', 'y': 'LGA'}
            )
            st.plotly_chart(fig3, use_container_width=True)
        
        else:
            st.warning("No temporal data available.")
    
    with tab3:
        st.subheader("Hotspot Detection")
        
        # Display hotspots if available
        if not hotspots.empty:
            st.success(f"🔥 {len(hotspots)} hotspots identified")
            
            # Hotspot rankings
            hotspot_display = hotspots[['LGA', 'Enhanced_Risk_Category', 'Composite_Risk_Score', 'Recent_Cases_Sum']].copy()
            hotspot_display.columns = ['LGA', 'Risk Category', 'Risk Score', 'Recent Cases']
            hotspot_display['Risk Score'] = hotspot_display['Risk Score'].round(3)
            
            st.dataframe(hotspot_display, use_container_width=True)
            
        else:
            # Show high-risk areas from enhanced risk data
            if not filtered_spatial.empty:
                high_risk_areas = filtered_spatial[
                    filtered_spatial.get('Enhanced_Risk_Category', filtered_spatial.get('Risk_Category', '')).isin(['Critical', 'Very High', 'High'])
                ]
                
                if not high_risk_areas.empty:
                    st.warning(f"⚠️ {len(high_risk_areas)} high-risk areas identified")
                    
                    display_cols = ['LGA', 'Total_Positive', 'Positivity_Rate']
                    if 'Enhanced_Risk_Category' in high_risk_areas.columns:
                        display_cols.insert(1, 'Enhanced_Risk_Category')
                    elif 'Risk_Category' in high_risk_areas.columns:
                        display_cols.insert(1, 'Risk_Category')
                    
                    risk_display = high_risk_areas[display_cols].copy()
                    if 'Positivity_Rate' in risk_display.columns:
                        risk_display['Positivity_Rate'] = risk_display['Positivity_Rate'].round(3)
                    
                    st.dataframe(risk_display, use_container_width=True)
                else:
                    st.info("No high-risk areas identified with current filters.")
        
        # Alert system
        if insights and 'recommendations' in insights:
            st.subheader("🚨 Alert System")
            
            recommendations = insights['recommendations']
            
            if recommendations.get('immediate_attention'):
                st.markdown('<div class="alert-high"><strong>🔴 IMMEDIATE ATTENTION REQUIRED:</strong><br>' + 
                          ', '.join(recommendations['immediate_attention']) + '</div>', unsafe_allow_html=True)
            
            if recommendations.get('monitoring_required'):
                st.markdown('<div class="alert-medium"><strong>🟡 ENHANCED MONITORING:</strong><br>' + 
                          ', '.join(recommendations['monitoring_required']) + '</div>', unsafe_allow_html=True)
            
            if not recommendations.get('immediate_attention') and not recommendations.get('monitoring_required'):
                st.markdown('<div class="alert-low"><strong>🟢 CURRENT STATUS: LOW ALERT</strong><br>' + 
                          'No immediate interventions required based on current data.</div>', unsafe_allow_html=True)
    
    with tab4:
        st.subheader("Outbreak Predictions")
        
        if not predictions.empty:
            st.success(f"📊 Predictions generated for {predictions['LGA'].nunique()} locations")
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                total_predicted = predictions['Predicted_Cases'].sum()
                st.metric("Total Predicted Cases (4 weeks)", f"{total_predicted:.1f}")
            
            with col2:
                avg_weekly = predictions.groupby('Week_Ahead')['Predicted_Cases'].sum().mean()
                st.metric("Average Weekly Prediction", f"{avg_weekly:.1f}")
            
            with col3:
                high_pred_areas = len(predictions[predictions['Predicted_Cases'] >= 2]['LGA'].unique())
                st.metric("Areas with High Predictions", high_pred_areas)
            
            # Prediction trends
            weekly_pred = predictions.groupby('Week_Ahead')['Predicted_Cases'].sum().reset_index()
            
            fig = px.line(
                weekly_pred,
                x='Week_Ahead',
                y='Predicted_Cases',
                title='4-Week Prediction Trend',
                markers=True,
                labels={'Week_Ahead': 'Weeks Ahead', 'Predicted_Cases': 'Predicted Cases'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Top predicted areas
            top_predictions = predictions.groupby('LGA')['Predicted_Cases'].sum().nlargest(10).reset_index()
            
            fig2 = px.bar(
                top_predictions,
                x='Predicted_Cases',
                y='LGA',
                orientation='h',
                title='Top 10 LGAs - Predicted Cases (Next 4 Weeks)',
                labels={'Predicted_Cases': 'Predicted Cases', 'LGA': 'LGA'}
            )
            st.plotly_chart(fig2, use_container_width=True)
            
            # Detailed predictions table
            st.subheader("Detailed Predictions")
            pred_table = predictions.pivot(index='LGA', columns='Week_Ahead', values='Predicted_Cases').round(1)
            pred_table.columns = [f'Week {col}' for col in pred_table.columns]
            st.dataframe(pred_table, use_container_width=True)
            
        else:
            st.warning("No prediction data available. This may be due to insufficient historical data or model training issues.")
            
            # Show simple trend analysis instead
            if not weekly_aggregates.empty:
                st.info("Showing recent trends instead:")
                recent_data = weekly_aggregates.groupby(['Year', 'EpiWeek'])['Positive_Cases'].sum().tail(12)
                
                fig = px.line(
                    x=range(len(recent_data)),
                    y=recent_data.values,
                    title='Recent 12-Week Trend',
                    labels={'x': 'Weeks Ago (Reverse Order)', 'y': 'Cases'}
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.subheader("Upload and Run Custom Pipeline")
        st.write("Upload your dataset (CSV) to process through the pipeline and view results.")

        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], key="pipeline_upload")

        if uploaded_file:
            raw_input_path = "./uploads/input.csv"
            os.makedirs("./uploads", exist_ok=True)
            with open(raw_input_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success("✅ File uploaded successfully!")

            # Cleaning
            cleaned_path = "./Cleaned_Data/full_dataset.csv"
            df_cleaned = run_cleaning_pipeline(raw_input_path, output_dir="./Cleaned_Data")
            st.write("### 🧹 Cleaned Data Sample")
            st.dataframe(df_cleaned.head())

            # Modelling
            df, weekly, monthly, spatial = run_modelling_pipeline(
                cleaned_path, output_dir="./Model_Ready_Data"
            )

            # Analysis
            risk_summary, predictions, hotspots = run_analysis_pipeline(
                data_dir="./Model_Ready_Data", output_dir="./Analysis_Results"
            )

            # Display results
            st.write("### 📍 Risk Summary by State")
            st.dataframe(risk_summary)

            st.write("### 📈 Future Predictions (sample)")
            st.line_chart(predictions.set_index("Week")["Predicted_Cases"])

            st.write("### 🔥 Identified Hotspots (sample)")
            st.dataframe(hotspots.head())

            st.success("✅ Pipeline complete. Results saved in `Analysis_Results/`")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Lassa Fever Outbreak Prediction System | Ajayi Charity</p>
        <p>Dashboard last updated: {} | Data coverage: 2020-2024</p>
    </div>
    """.format(datetime.now().strftime("%Y-%m-%d %H:%M")), unsafe_allow_html=True)

if __name__ == "__main__":
    main()