"""Custom styles and CSS for the Streamlit app."""

import streamlit as st

# Color palette
COLORS = {
    "primary": "#6366f1",      # Indigo
    "secondary": "#8b5cf6",    # Purple
    "success": "#10b981",      # Emerald
    "warning": "#f59e0b",      # Amber
    "error": "#ef4444",        # Red
    "background": "#0f0f0f",   # Near black
    "surface": "#1a1a1a",      # Dark gray
    "surface_light": "#2a2a2a", # Lighter gray
    "text": "#ffffff",         # White
    "text_muted": "#a1a1aa",   # Gray
    
    # Platform colors
    "instagram": "#E4405F",
    "spotify": "#1DB954",
    
    # Chart colors for metrics
    "chart": [
        "#6366f1",  # Indigo - primary
        "#8b5cf6",  # Purple
        "#06b6d4",  # Cyan
        "#10b981",  # Emerald
        "#f59e0b",  # Amber
        "#ef4444",  # Red
    ],
    
    # Forecast confidence bands
    "forecast_bands": {
        "q5_95": "rgba(99, 102, 241, 0.15)",   # Widest band
        "q25_75": "rgba(99, 102, 241, 0.30)",  # Middle band
        "median": "#6366f1",                    # Median line
    },
}


def apply_custom_css():
    """Apply custom CSS to the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Global styles */
        .stApp {
            background-color: #0f0f0f;
        }
        
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        
        /* Custom header */
        .app-header {
            padding: 1rem 0 2rem 0;
            border-bottom: 1px solid #2a2a2a;
            margin-bottom: 2rem;
        }
        
        .app-title {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        
        .app-subtitle {
            color: #a1a1aa;
            font-size: 1rem;
            margin-top: 0.5rem;
        }
        
        /* Cards */
        .metric-card {
            background: linear-gradient(135deg, #1a1a1a 0%, #2a2a2a 100%);
            border-radius: 12px;
            padding: 1.5rem;
            border: 1px solid #3a3a3a;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
        }
        
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        
        .metric-label {
            font-size: 0.875rem;
            color: #a1a1aa;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        .metric-change {
            font-size: 0.875rem;
            margin-top: 0.5rem;
        }
        
        .metric-change.positive {
            color: #10b981;
        }
        
        .metric-change.negative {
            color: #ef4444;
        }
        
        /* Artist card */
        .artist-card {
            background: #1a1a1a;
            border-radius: 16px;
            padding: 1.5rem;
            border: 1px solid #2a2a2a;
            display: flex;
            align-items: center;
            gap: 1rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .artist-card:hover {
            background: #2a2a2a;
            border-color: #6366f1;
        }
        
        .artist-image {
            width: 64px;
            height: 64px;
            border-radius: 50%;
            object-fit: cover;
            background: #3a3a3a;
        }
        
        .artist-info h3 {
            margin: 0;
            font-size: 1.25rem;
            color: #ffffff;
        }
        
        .artist-info p {
            margin: 0.25rem 0 0 0;
            color: #a1a1aa;
            font-size: 0.875rem;
        }
        
        /* Search input */
        .stTextInput > div > div > input {
            background-color: #1a1a1a;
            border: 2px solid #2a2a2a;
            border-radius: 12px;
            color: #ffffff;
            padding: 0.75rem 1rem;
            font-size: 1rem;
        }
        
        .stTextInput > div > div > input:focus {
            border-color: #6366f1;
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2);
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.75rem 1.5rem;
            font-weight: 600;
            transition: all 0.2s;
        }
        
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        }
        
        /* Secondary button style */
        .secondary-btn > button {
            background: transparent;
            border: 2px solid #6366f1;
            color: #6366f1;
        }
        
        .secondary-btn > button:hover {
            background: rgba(99, 102, 241, 0.1);
        }
        
        /* Platform badges */
        .platform-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.375rem 0.75rem;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        
        .platform-badge.instagram {
            background: rgba(228, 64, 95, 0.15);
            color: #E4405F;
        }
        
        .platform-badge.spotify {
            background: rgba(29, 185, 84, 0.15);
            color: #1DB954;
        }
        
        /* Data table */
        .dataframe {
            background: #1a1a1a !important;
            border-radius: 12px;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: #1a1a1a;
            border-radius: 10px;
            color: #a1a1aa;
            border: 1px solid #2a2a2a;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            color: white;
            border: none;
        }
        
        /* Progress bar */
        .stProgress > div > div > div > div {
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        }
        
        /* Spinner */
        .stSpinner > div {
            border-top-color: #6366f1 !important;
        }
        
        /* Expander */
        .streamlit-expanderHeader {
            background: #1a1a1a;
            border-radius: 10px;
        }
        
        /* Info/Warning/Error boxes */
        .stAlert {
            border-radius: 12px;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #1a1a1a;
            border-right: 1px solid #2a2a2a;
        }
        
        [data-testid="stSidebar"] .stMarkdown h1 {
            font-size: 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Render the app header."""
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">🎵 Soundcharts Forecast</h1>
            <p class="app-subtitle">Prédiction de métriques artistes avec Granite TTM R2</p>
        </div>
        """,
        unsafe_allow_html=True,
    )