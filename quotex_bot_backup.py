import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv
from pyquotex.stable_api import Quotex
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import EMAIndicator, MACD, ADXIndicator, SMAIndicator, PSARIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from telegram import Bot, Update
from telegram.ext import Application, CommandHandler, ContextTypes
from telegram.error import TelegramError
import logging
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from io import BytesIO

# Load environment variables from .env file if it exists
load_dotenv(override=False)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QuotexSignalsBot:
    def __init__(self):
        self.quotex_email = os.getenv('QUOTEX_EMAIL')
        self.quotex_password = os.getenv('QUOTEX_PASSWORD')
        self.telegram_bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
        
        if not all([self.quotex_email, self.quotex_password, self.telegram_bot_token]):
            raise ValueError("Missing required environment variables. Please check your .env file.")
        
        self.client = None
        self.telegram_bot = None
        self.telegram_app = None
        self.active_users = {}  # Dictionary to track active users and their settings
        self.broadcast_enabled = True  # For channel broadcasting
        self.broadcast_channels = []  # List of channel IDs to broadcast to
        self.all_assets = ['USDARS_otc', 'USDBRL_otc', 'USDMXN_otc', 'NZDJPY_otc', 'USDCAD_otc']
        self.timeframe = 60
        self.signal_history = []
        self.special_signal_history = []
        self.min_payout = 80  # Minimum payout percentage
        self.max_payout = 98  # Maximum payout percentage
        self.active_signals = []  # Track signals to check results
        self.signal_counter = 0  # Counter to track when to send special signals
        self.pair_last_send_time = {}  # Track when each pair last sent a signal
        self.pair_cooldown_minutes = 3  # Don't send same pair for 3 minutes
        self.user_signal_results = {}  # Track signal results per user: {user_id: [{signal_data, result}]}
        
    async def connect_quotex(self):
        """Connect to Quotex account"""
        try:
            self.client = Quotex(
                email=self.quotex_email,
                password=self.quotex_password,
                lang="en"
            )
            
            check, reason = await self.client.connect()
            
            if check:
                logger.info("✅ Successfully connected to Quotex")
                return True
            else:
                logger.error(f"❌ Failed to connect to Quotex: {reason}")
                return False
                
        except Exception as e:
            error_msg = str(e)
            logger.error(f"❌ Quotex connection error: {error_msg}")
            
            if "Login failed" in error_msg:
                logger.error("📧 Please verify your Quotex credentials are correct:")
                logger.error(f"   - Email: {self.quotex_email}")
                logger.error("   - Check QUOTEX_PASSWORD in Secrets")
                logger.error("   - Ensure 2FA is disabled or you can enter the PIN code")
                logger.error("   - Try logging in manually at https://qxbroker.com to verify")
            
            return False
    
    def detect_candlestick_patterns(self, df):
        """Detect candlestick patterns for enhanced signal generation"""
        patterns = {
            'hammer': 0,
            'shooting_star': 0,
            'bullish_engulfing': 0,
            'bearish_engulfing': 0,
            'doji': 0,
            'pin_bar_bull': 0,
            'pin_bar_bear': 0,
            'three_white_soldiers': 0,
            'three_black_crows': 0
        }
        
        if len(df) < 4:
            return patterns
        
        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]
        prev_3 = df.iloc[-4]
        
        body = abs(last['close'] - last['open'])
        candle_range = last['high'] - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])
        lower_wick = min(last['open'], last['close']) - last['low']
        
        prev_body = abs(prev['close'] - prev['open'])
        
        # Hammer Pattern (Bullish reversal at support)
        if candle_range > 0 and lower_wick > body * 2 and upper_wick < body * 0.3 and last['close'] > last['open']:
            patterns['hammer'] = 35
        
        # Shooting Star Pattern (Bearish reversal at resistance)
        if candle_range > 0 and upper_wick > body * 2 and lower_wick < body * 0.3 and last['close'] < last['open']:
            patterns['shooting_star'] = 35
        
        # Bullish Engulfing
        if (prev['close'] < prev['open'] and  # Previous candle bearish
            last['close'] > last['open'] and  # Current candle bullish
            last['open'] <= prev['close'] and  # Opens at or below prev close
            last['close'] >= prev['open']):    # Closes at or above prev open
            patterns['bullish_engulfing'] = 40
        
        # Bearish Engulfing
        if (prev['close'] > prev['open'] and  # Previous candle bullish
            last['close'] < last['open'] and  # Current candle bearish
            last['open'] >= prev['close'] and  # Opens at or above prev close
            last['close'] <= prev['open']):    # Closes at or below prev open
            patterns['bearish_engulfing'] = 40
        
        # Doji (Indecision)
        if body < candle_range * 0.1 and candle_range > 0:
            patterns['doji'] = 15
        
        # Pin Bar Bullish (Long lower wick)
        if candle_range > 0 and lower_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bull'] = 30
        
        # Pin Bar Bearish (Long upper wick)
        if candle_range > 0 and upper_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bear'] = 30
        
        # Three White Soldiers (Strong bullish)
        if (prev_2['close'] > prev_2['open'] and
            prev['close'] > prev['open'] and
            last['close'] > last['open'] and
            prev['close'] > prev_2['close'] and
            last['close'] > prev['close']):
            patterns['three_white_soldiers'] = 45
        
        # Three Black Crows (Strong bearish)
        if (prev_2['close'] < prev_2['open'] and
            prev['close'] < prev['open'] and
            last['close'] < last['open'] and
            prev['close'] < prev_2['close'] and
            last['close'] < prev['close']):
            patterns['three_black_crows'] = 45
        
        return patterns
    
    def detect_order_blocks(self, df):
        """Detect institutional order blocks - Enhanced for liquidation zones"""
        order_blocks = {'bullish_ob': 0, 'bearish_ob': 0, 'strength': 0}
        
        if len(df) < 15:
            return order_blocks
        
        recent = df.tail(15)
        avg_range = (recent['high'] - recent['low']).mean()
        
        for i in range(-15, -1):
            try:
                curr = df.iloc[i]
                next_candle = df.iloc[i + 1]
                curr_range = curr['high'] - curr['low']
                next_range = next_candle['high'] - next_candle['low']
                
                # ENHANCED: Bullish Order Block with volume/range analysis
                if (curr['close'] < curr['open'] and  # Bearish candle
                    next_candle['close'] > next_candle['open'] and  # Bullish candle
                    next_candle['close'] > curr['high']):  # Break above
                    
                    # Stronger signal if large candles (institutional activity)
                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bullish_ob'] = 55  # Increased from 40
                        order_blocks['strength'] = 2
                    else:
                        order_blocks['bullish_ob'] = 45
                        order_blocks['strength'] = 1
                    break
                
                # ENHANCED: Bearish Order Block with volume/range analysis
                if (curr['close'] > curr['open'] and  # Bullish candle
                    next_candle['close'] < next_candle['open'] and  # Bearish candle
                    next_candle['close'] < curr['low']):  # Break below
                    
                    # Stronger signal if large candles (institutional activity)
                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bearish_ob'] = 55  # Increased from 40
                        order_blocks['strength'] = 2
                    else:
                        order_blocks['bearish_ob'] = 45
                        order_blocks['strength'] = 1
                    break
            except:
                continue
        
        return order_blocks
    
    def detect_fair_value_gap(self, df):
        """Detect Fair Value Gaps (FVG) - imbalance zones"""
        fvg = {'bullish_fvg': 0, 'bearish_fvg': 0}
        
        if len(df) < 3:
            return fvg
        
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]
        
        # Bullish FVG: Gap between prev_2 high and curr low
        if prev_2['high'] < curr['low']:
            gap_size = (curr['low'] - prev_2['high']) / prev_2['high']
            if gap_size > 0.0005:  # Significant gap
                fvg['bullish_fvg'] = 35
        
        # Bearish FVG: Gap between prev_2 low and curr high
        if prev_2['low'] > curr['high']:
            gap_size = (prev_2['low'] - curr['high']) / curr['high']
            if gap_size > 0.0005:
                fvg['bearish_fvg'] = 35
        
        return fvg
    
    def detect_break_of_structure(self, df):
        """Detect Break of Structure (BOS) and Market Structure Shift (MSS)"""
        bos = {'bullish_bos': 0, 'bearish_bos': 0}
        
        if len(df) < 20:
            return bos
        
        recent_highs = df['high'].tail(10)
        recent_lows = df['low'].tail(10)
        current_price = df.iloc[-1]['close']
        
        # Bullish BOS: Price breaks above recent high
        recent_high = recent_highs.max()
        if current_price > recent_high * 1.0003:  # Break with momentum
            bos['bullish_bos'] = 45
        
        # Bearish BOS: Price breaks below recent low
        recent_low = recent_lows.min()
        if current_price < recent_low * 0.9997:  # Break with momentum
            bos['bearish_bos'] = 45
        
        return bos
    
    def detect_liquidity_grab(self, df):
        """Detect liquidity sweep/grab patterns - Enhanced for liquidation zones"""
        liquidity = {'buy_liquidity_grab': 0, 'sell_liquidity_grab': 0, 'stop_hunt': False}
        
        if len(df) < 10:
            return liquidity
        
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]
        
        # Check for equal highs/lows (liquidity pools) - Extended lookback
        recent_10 = df.tail(10)
        highs = recent_10['high'].values
        lows = recent_10['low'].values
        
        # ENHANCED: Bullish liquidity grab with wick analysis
        if len(lows) >= 3:
            # Find recent equal lows (stop loss clusters)
            equal_lows = [l for l in lows[:-1] if abs(l - lows[-2]) / lows[-2] < 0.001]
            
            if len(equal_lows) >= 2:
                min_eq_low = min(equal_lows)
                
                # Strong liquidity sweep: Break below with long wick, then close above
                wick_below = curr['low'] < min_eq_low
                strong_reversal = curr['close'] > curr['open'] and curr['close'] > prev['high']
                long_lower_wick = (min(curr['open'], curr['close']) - curr['low']) > (curr['high'] - curr['low']) * 0.4
                
                if wick_below and strong_reversal:
                    liquidity['buy_liquidity_grab'] = 65  # Increased from 50
                    liquidity['stop_hunt'] = True
                elif wick_below and long_lower_wick and curr['close'] > curr['open']:
                    liquidity['buy_liquidity_grab'] = 55
                    liquidity['stop_hunt'] = True
        
        # ENHANCED: Bearish liquidity grab with wick analysis
        if len(highs) >= 3:
            # Find recent equal highs (stop loss clusters)
            equal_highs = [h for h in highs[:-1] if abs(h - highs[-2]) / highs[-2] < 0.001]
            
            if len(equal_highs) >= 2:
                max_eq_high = max(equal_highs)
                
                # Strong liquidity sweep: Break above with long wick, then close below
                wick_above = curr['high'] > max_eq_high
                strong_reversal = curr['close'] < curr['open'] and curr['close'] < prev['low']
                long_upper_wick = (curr['high'] - max(curr['open'], curr['close'])) > (curr['high'] - curr['low']) * 0.4
                
                if wick_above and strong_reversal:
                    liquidity['sell_liquidity_grab'] = 65  # Increased from 50
                    liquidity['stop_hunt'] = True
                elif wick_above and long_upper_wick and curr['close'] < curr['open']:
                    liquidity['sell_liquidity_grab'] = 55
                    liquidity['stop_hunt'] = True
        
        return liquidity
    
    def detect_support_resistance_flip(self, df):
        """Detect support becoming resistance and vice versa"""
        sr_flip = {'support_to_resistance': 0, 'resistance_to_support': 0}
        
        if len(df) < 15:
            return sr_flip
        
        curr_price = df.iloc[-1]['close']
        prev_price = df.iloc[-2]['close']
        
        # Find previous support/resistance zones
        recent_data = df.tail(15)
        pivot_highs = recent_data.nlargest(3, 'high')['high'].mean()
        pivot_lows = recent_data.nsmallest(3, 'low')['low'].mean()
        
        # Resistance to Support: Price was below, now breaking above and holding
        if prev_price < pivot_highs and curr_price > pivot_highs:
            sr_flip['resistance_to_support'] = 35
        
        # Support to Resistance: Price was above, now breaking below and holding
        if prev_price > pivot_lows and curr_price < pivot_lows:
            sr_flip['support_to_resistance'] = 35
        
        return sr_flip
    
    def detect_power_of_three(self, df):
        """Detect Power of Three pattern: Accumulation → Manipulation → Expansion"""
        pot = {'bullish_pot': 0, 'bearish_pot': 0}
        
        if len(df) < 10:
            return pot
        
        recent = df.tail(10)
        
        # Look for consolidation (accumulation), fake move (manipulation), then strong move (expansion)
        volatility = recent['high'] - recent['low']
        avg_volatility = volatility.mean()
        
        last_3 = df.tail(3)
        
        # Bullish POT: Low volatility → downward spike → strong upward move
        if (volatility.iloc[-4:-1].mean() < avg_volatility * 0.7 and  # Accumulation (low volatility)
            last_3.iloc[1]['low'] < last_3.iloc[0]['low'] and  # Manipulation (downward spike)
            last_3.iloc[2]['close'] > last_3.iloc[0]['high']):  # Expansion (strong up move)
            pot['bullish_pot'] = 55
        
        # Bearish POT: Low volatility → upward spike → strong downward move
        if (volatility.iloc[-4:-1].mean() < avg_volatility * 0.7 and
            last_3.iloc[1]['high'] > last_3.iloc[0]['high'] and
            last_3.iloc[2]['close'] < last_3.iloc[0]['low']):
            pot['bearish_pot'] = 55
        
        return pot
    
    def detect_institutional_candle(self, df):
        """Detect large institutional candles with significant volume/range"""
        inst = {'bullish_inst': 0, 'bearish_inst': 0}
        
        if len(df) < 20:
            return inst
        
        curr = df.iloc[-1]
        avg_range = (df['high'] - df['low']).tail(20).mean()
        curr_range = curr['high'] - curr['low']
        
        # Institutional candle: 2x average range
        if curr_range > avg_range * 2:
            if curr['close'] > curr['open']:  # Bullish
                inst['bullish_inst'] = 40
            else:  # Bearish
                inst['bearish_inst'] = 40
        
        return inst
    
    def detect_double_top_bottom(self, df):
        """Detect Double Top and Double Bottom reversal patterns"""
        patterns = {'double_top': 0, 'double_bottom': 0}
        
        if len(df) < 20:
            return patterns
        
        recent = df.tail(20)
        highs = recent['high'].values
        lows = recent['low'].values
        current_price = df.iloc[-1]['close']
        
        # Double Top: Two peaks at similar levels followed by breakdown
        peaks = []
        for i in range(2, len(highs) - 2):
            if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1] and highs[i] > highs[i+2]:
                peaks.append((i, highs[i]))
        
        if len(peaks) >= 2:
            last_two_peaks = peaks[-2:]
            if abs(last_two_peaks[0][1] - last_two_peaks[1][1]) / last_two_peaks[0][1] < 0.002:
                middle_low = min(lows[last_two_peaks[0][0]:last_two_peaks[1][0]])
                if current_price < middle_low:
                    patterns['double_top'] = 45
        
        # Double Bottom: Two troughs at similar levels followed by breakout
        troughs = []
        for i in range(2, len(lows) - 2):
            if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1] and lows[i] < lows[i+2]:
                troughs.append((i, lows[i]))
        
        if len(troughs) >= 2:
            last_two_troughs = troughs[-2:]
            if abs(last_two_troughs[0][1] - last_two_troughs[1][1]) / last_two_troughs[0][1] < 0.002:
                middle_high = max(highs[last_two_troughs[0][0]:last_two_troughs[1][0]])
                if current_price > middle_high:
                    patterns['double_bottom'] = 45
        
        return patterns
    
    def detect_candle_trap(self, df):
        """Detect Candle Trap Pattern (fake breakout followed by reversal)"""
        trap = {'bullish_trap': 0, 'bearish_trap': 0}
        
        if len(df) < 10:
            return trap
        
        recent = df.tail(10)
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]
        
        recent_high = recent['high'].iloc[:-1].max()
        recent_low = recent['low'].iloc[:-1].min()
        
        # Bullish Trap (Bearish fake breakout reversed): Break below support then close above
        if (prev['close'] < recent_low and  # Fake breakdown
            curr['close'] > prev['open'] and  # Strong reversal up
            curr['close'] > recent_low):
            trap['bullish_trap'] = 40
        
        # Bearish Trap (Bullish fake breakout reversed): Break above resistance then close below
        if (prev['close'] > recent_high and  # Fake breakout
            curr['close'] < prev['open'] and  # Strong reversal down
            curr['close'] < recent_high):
            trap['bearish_trap'] = 40
        
        return trap
    
    def detect_exhaustion_patterns(self, df):
        """
        Detect M1/M2 and W1/W2 exhaustion patterns
        M1/M2 = Bearish exhaustion (downtrend pullbacks in uptrend)
        W1/W2 = Bullish exhaustion (uptrend pullbacks in downtrend)
        """
        exhaustion = {
            'm1': 0, 'm2': 0,  # Bearish exhaustion
            'w1': 0, 'w2': 0,  # Bullish exhaustion
            'pattern_type': None
        }
        
        if len(df) < 25:
            return exhaustion
        
        recent = df.tail(25)
        curr = df.iloc[-1]
        
        # Identify swing highs and lows
        highs = []
        lows = []
        
        for i in range(2, len(recent) - 2):
            # Swing High: Higher than surrounding candles
            if (recent.iloc[i]['high'] > recent.iloc[i-1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i-2]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i+2]['high']):
                highs.append((i, recent.iloc[i]['high']))
            
            # Swing Low: Lower than surrounding candles
            if (recent.iloc[i]['low'] < recent.iloc[i-1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i-2]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i+2]['low']):
                lows.append((i, recent.iloc[i]['low']))
        
        # M PATTERNS (Bearish Exhaustion in Uptrend)
        if len(highs) >= 2 and len(lows) >= 1:
            # Check for M1: First lower high in uptrend
            if highs[-1][1] < highs[-2][1]:  # Lower high
                # Check if we're still in uptrend context
                if curr['close'] > recent.iloc[0]['close']:
                    exhaustion['m1'] = 50
                    exhaustion['pattern_type'] = 'M1'
                    
                    # M2: Second lower high with potential reversal
                    if len(highs) >= 3:
                        if highs[-2][1] < highs[-3][1]:  # Sequential lower highs
                            # Check for reversal confirmation
                            if curr['close'] < curr['open']:  # Bearish candle
                                exhaustion['m2'] = 65  # Stronger signal
                                exhaustion['pattern_type'] = 'M2'
        
        # W PATTERNS (Bullish Exhaustion in Downtrend)
        if len(lows) >= 2 and len(highs) >= 1:
            # Check for W1: First higher low in downtrend
            if lows[-1][1] > lows[-2][1]:  # Higher low
                # Check if we're still in downtrend context
                if curr['close'] < recent.iloc[0]['close']:
                    exhaustion['w1'] = 50
                    exhaustion['pattern_type'] = 'W1'
                    
                    # W2: Second higher low with potential reversal
                    if len(lows) >= 3:
                        if lows[-2][1] > lows[-3][1]:  # Sequential higher lows
                            # Check for reversal confirmation
                            if curr['close'] > curr['open']:  # Bullish candle
                                exhaustion['w2'] = 65  # Stronger signal
                                exhaustion['pattern_type'] = 'W2'
        
        return exhaustion
    
    def detect_hidden_divergence(self, df):
        """
        Detect HIDDEN divergences - More powerful continuation signals
        Hidden Bullish: Price makes higher low, RSI makes lower low (trend continuation)
        Hidden Bearish: Price makes lower high, RSI makes higher high (trend continuation)
        """
        divergence = {
            'hidden_bullish': 0,
            'hidden_bearish': 0,
            'strength': 0
        }
        
        if len(df) < 30:
            return divergence
        
        recent = df.tail(30)
        
        # Find swing points in price
        price_lows = []
        price_highs = []
        
        for i in range(3, len(recent) - 3):
            # Price swing lows
            if (recent.iloc[i]['low'] < recent.iloc[i-1]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i-2]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+1]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+2]['low']):
                price_lows.append((i, recent.iloc[i]['low'], recent.iloc[i]['rsi']))
            
            # Price swing highs
            if (recent.iloc[i]['high'] > recent.iloc[i-1]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i-2]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+1]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+2]['high']):
                price_highs.append((i, recent.iloc[i]['high'], recent.iloc[i]['rsi']))
        
        # Hidden Bullish Divergence (in uptrend - continuation signal)
        if len(price_lows) >= 2:
            # Price making higher lows, RSI making lower lows
            if (price_lows[-1][1] > price_lows[-2][1] and  # Higher low in price
                price_lows[-1][2] < price_lows[-2][2]):     # Lower low in RSI
                divergence['hidden_bullish'] = 70  # Very strong continuation signal
                divergence['strength'] = 2
        
        # Hidden Bearish Divergence (in downtrend - continuation signal)
        if len(price_highs) >= 2:
            # Price making lower highs, RSI making higher highs
            if (price_highs[-1][1] < price_highs[-2][1] and  # Lower high in price
                price_highs[-1][2] > price_highs[-2][2]):     # Higher high in RSI
                divergence['hidden_bearish'] = 70  # Very strong continuation signal
                divergence['strength'] = 2
        
        return divergence
    
    def detect_volume_profile(self, df):
        """
        Advanced Volume Profile Analysis - Find high volume nodes
        These act as strong support/resistance levels
        """
        profile = {
            'volume_support': 0,
            'volume_resistance': 0,
            'volume_breakout': 0
        }
        
        if len(df) < 50:
            return profile
        
        recent = df.tail(50)
        curr_price = df.iloc[-1]['close']
        
        # Calculate volume at price levels
        price_bins = 20
        price_min = recent['low'].min()
        price_max = recent['high'].max()
        bin_size = (price_max - price_min) / price_bins
        
        if bin_size == 0:
            return profile
        
        volume_at_price = {}
        
        for _, row in recent.iterrows():
            # Distribute volume across price range of candle
            candle_min = row['low']
            candle_max = row['high']
            
            for price in [candle_min, (candle_min + candle_max)/2, candle_max]:
                bin_idx = int((price - price_min) / bin_size)
                if bin_idx >= price_bins:
                    bin_idx = price_bins - 1
                if bin_idx < 0:
                    bin_idx = 0
                    
                if bin_idx not in volume_at_price:
                    volume_at_price[bin_idx] = 0
                volume_at_price[bin_idx] += row.get('volume', 1)
        
        # Find high volume nodes (HVN) - Point of Control (POC)
        if volume_at_price:
            max_volume = max(volume_at_price.values())
            avg_volume = sum(volume_at_price.values()) / len(volume_at_price)
            
            # Find current price bin
            curr_bin = int((curr_price - price_min) / bin_size)
            if curr_bin >= price_bins:
                curr_bin = price_bins - 1
            if curr_bin < 0:
                curr_bin = 0
            
            # Check for volume support (high volume below current price)
            for bin_idx in range(0, curr_bin):
                if bin_idx in volume_at_price:
                    if volume_at_price[bin_idx] > avg_volume * 1.5:
                        profile['volume_support'] = 55
                        break
            
            # Check for volume resistance (high volume above current price)
            for bin_idx in range(curr_bin + 1, price_bins):
                if bin_idx in volume_at_price:
                    if volume_at_price[bin_idx] > avg_volume * 1.5:
                        profile['volume_resistance'] = 55
                        break
            
            # Volume breakout - breaking through high volume node
            if curr_bin in volume_at_price:
                if volume_at_price[curr_bin] > avg_volume * 2:
                    profile['volume_breakout'] = 65  # Strong breakout signal
        
        return profile
    
    def detect_volatility_squeeze(self, df):
        """
        Detect Bollinger Band Squeeze - Volatility contraction before expansion
        When bands tighten, big move is coming
        """
        squeeze = {
            'bullish_breakout': 0,
            'bearish_breakout': 0,
            'squeeze_detected': False
        }
        
        if len(df) < 30:
            return squeeze
        
        recent = df.tail(30)
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Calculate Bollinger Band width over time
        bb_widths = []
        for i in range(len(recent) - 5):
            window = recent.iloc[i:i+5]
            width = (window['bb_upper'].iloc[-1] - window['bb_lower'].iloc[-1]) / window['bb_middle'].iloc[-1]
            bb_widths.append(width)
        
        if len(bb_widths) < 10:
            return squeeze
        
        current_width = bb_widths[-1]
        avg_width = sum(bb_widths) / len(bb_widths)
        
        # Squeeze detected when width is significantly below average
        if current_width < avg_width * 0.7:
            squeeze['squeeze_detected'] = True
            
            # Bullish breakout from squeeze
            if (prev['close'] <= prev['bb_upper'] and
                curr['close'] > curr['bb_upper']):
                squeeze['bullish_breakout'] = 75  # Very strong signal
            
            # Bearish breakout from squeeze
            if (prev['close'] >= prev['bb_lower'] and
                curr['close'] < curr['bb_lower']):
                squeeze['bearish_breakout'] = 75  # Very strong signal
        
        return squeeze
    
    def detect_multi_indicator_confluence(self, df):
        """
        Detect when multiple indicators align - Power zones
        When 3+ indicators agree, signal is extremely strong
        """
        confluence = {
            'bullish_confluence': 0,
            'bearish_confluence': 0,
            'indicator_count': 0
        }
        
        if len(df) < 5:
            return confluence
        
        last = df.iloc[-1]
        prev = df.iloc[-2]
        
        bullish_signals = 0
        bearish_signals = 0
        
        # RSI signal
        if last['rsi'] < 30:
            bullish_signals += 1
        elif last['rsi'] > 70:
            bearish_signals += 1
        
        # MACD signal
        if last['macd'] > last['macd_signal'] and prev['macd'] <= prev['macd_signal']:
            bullish_signals += 1
        elif last['macd'] < last['macd_signal'] and prev['macd'] >= prev['macd_signal']:
            bearish_signals += 1
        
        # Stochastic signal
        if last['stoch_k'] < 20:
            bullish_signals += 1
        elif last['stoch_k'] > 80:
            bearish_signals += 1
        
        # Bollinger Bands signal
        if last['close'] < last['bb_lower']:
            bullish_signals += 1
        elif last['close'] > last['bb_upper']:
            bearish_signals += 1
        
        # EMA alignment
        if (last['ema_9'] > last['ema_21'] and
            last['ema_21'] > last['ema_50']):
            bullish_signals += 1
        elif (last['ema_9'] < last['ema_21'] and
              last['ema_21'] < last['ema_50']):
            bearish_signals += 1
        
        # Award points based on confluence strength
        if bullish_signals >= 3:
            confluence['bullish_confluence'] = 60 + (bullish_signals - 3) * 15  # 60-90 points
            confluence['indicator_count'] = bullish_signals
        
        if bearish_signals >= 3:
            confluence['bearish_confluence'] = 60 + (bearish_signals - 3) * 15  # 60-90 points
            confluence['indicator_count'] = bearish_signals
        
        return confluence
    
    def detect_session_momentum(self, df):
        """
        Analyze momentum based on trading session characteristics
        Asian session: Lower volatility, range-bound
        London/NY: Higher volatility, trend moves
        """
        session = {
            'momentum_score': 0,
            'session_type': 'unknown'
        }
        
        if len(df) < 10:
            return session
        
        recent = df.tail(10)
        
        # Calculate recent volatility
        volatility = (recent['high'] - recent['low']).mean()
        avg_volatility = df.tail(50)['high'].subtract(df.tail(50)['low']).mean() if len(df) >= 50 else volatility
        
        # High momentum session (trending)
        if volatility > avg_volatility * 1.3:
            session['session_type'] = 'high_momentum'
            # Favor trend continuation
            if recent['close'].iloc[-1] > recent['close'].iloc[0]:
                session['momentum_score'] = 35  # Bullish momentum
            else:
                session['momentum_score'] = -35  # Bearish momentum
        
        # Low momentum session (ranging)
        elif volatility < avg_volatility * 0.7:
            session['session_type'] = 'low_momentum'
            # Favor mean reversion
            curr_price = df.iloc[-1]['close']
            recent_mean = recent['close'].mean()
            
            if curr_price < recent_mean * 0.998:
                session['momentum_score'] = 25  # Bullish reversion
            elif curr_price > recent_mean * 1.002:
                session['momentum_score'] = -25  # Bearish reversion
        
        return session
    
    def generate_chart_screenshot(self, df, signal):
        """Generate chart screenshot with indicators for signal"""
        try:
            # Create figure with subplots
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [3, 1, 1]})
            fig.patch.set_facecolor('#1a1a1a')
            
            # Get last 50 candles for chart
            df_chart = df.tail(50)
            
            # Price chart with candlesticks
            ax1.set_facecolor('#1a1a1a')
            for idx, row in df_chart.iterrows():
                color = '#00ff00' if row['close'] > row['open'] else '#ff0000'
                ax1.plot([idx, idx], [row['low'], row['high']], color=color, linewidth=1)
                ax1.plot([idx, idx], [row['open'], row['close']], color=color, linewidth=4)
            
            # Plot EMAs
            ax1.plot(df_chart.index, df_chart['ema_20'], color='#00bfff', linewidth=1.5, label='EMA 20', alpha=0.8)
            ax1.plot(df_chart.index, df_chart['ema_50'], color='#ffa500', linewidth=1.5, label='EMA 50', alpha=0.8)
            
            # Plot Bollinger Bands
            ax1.plot(df_chart.index, df_chart['bb_upper'], color='#9370db', linewidth=1, linestyle='--', alpha=0.6)
            ax1.plot(df_chart.index, df_chart['bb_middle'], color='#9370db', linewidth=1, alpha=0.6)
            ax1.plot(df_chart.index, df_chart['bb_lower'], color='#9370db', linewidth=1, linestyle='--', alpha=0.6)
            
            # Mark entry point
            entry_idx = df_chart.index[-1]
            entry_price = signal['entry_price']
            arrow_color = '#00ff00' if signal['direction'] == 'CALL' else '#ff0000'
            arrow_direction = '↑' if signal['direction'] == 'CALL' else '↓'
            ax1.scatter(entry_idx, entry_price, color=arrow_color, s=200, marker='^' if signal['direction'] == 'CALL' else 'v', zorder=5)
            ax1.text(entry_idx, entry_price, f" {arrow_direction} {signal['direction']}", color=arrow_color, fontsize=12, fontweight='bold')
            
            ax1.set_title(f"{signal['asset'].replace('_otc', '').upper()} - {signal['direction']} Signal @ {signal['payout']}%", 
                         color='white', fontsize=16, fontweight='bold')
            ax1.legend(loc='upper left', facecolor='#2a2a2a', edgecolor='white', fontsize=9)
            ax1.grid(True, alpha=0.2, color='white')
            ax1.tick_params(colors='white')
            
            # RSI Subplot
            ax2.set_facecolor('#1a1a1a')
            ax2.plot(df_chart.index, df_chart['rsi'], color='#ffff00', linewidth=1.5)
            ax2.axhline(y=70, color='#ff0000', linestyle='--', linewidth=1, alpha=0.5)
            ax2.axhline(y=30, color='#00ff00', linestyle='--', linewidth=1, alpha=0.5)
            ax2.axhline(y=50, color='white', linestyle='--', linewidth=0.5, alpha=0.3)
            ax2.set_ylabel('RSI', color='white', fontsize=10)
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.2, color='white')
            ax2.tick_params(colors='white')
            
            # MACD Subplot
            ax3.set_facecolor('#1a1a1a')
            ax3.plot(df_chart.index, df_chart['macd'], color='#00bfff', linewidth=1.5, label='MACD')
            ax3.plot(df_chart.index, df_chart['macd_signal'], color='#ffa500', linewidth=1.5, label='Signal')
            ax3.bar(df_chart.index, df_chart['macd_diff'], color=['#00ff00' if x > 0 else '#ff0000' for x in df_chart['macd_diff']], alpha=0.5)
            ax3.axhline(y=0, color='white', linestyle='--', linewidth=0.5, alpha=0.3)
            ax3.set_ylabel('MACD', color='white', fontsize=10)
            ax3.legend(loc='upper left', facecolor='#2a2a2a', edgecolor='white', fontsize=8)
            ax3.grid(True, alpha=0.2, color='white')
            ax3.tick_params(colors='white')
            
            plt.tight_layout()
            
            # Save to BytesIO
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=100, facecolor='#1a1a1a', edgecolor='none')
            buf.seek(0)
            plt.close(fig)
            
            return buf
        except Exception as e:
            logger.error(f"❌ Error generating chart: {str(e)}")
            return None
    
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command"""
        user_id = str(update.effective_user.id)
        
        # Register user if not already registered
        if user_id not in self.active_users:
            self.active_users[user_id] = {
                'paused': False,
                'special_signals': False,
                'username': update.effective_user.username or update.effective_user.first_name
            }
            logger.info(f"✅ New user registered: {self.active_users[user_id]['username']} (ID: {user_id})")
        
        await update.message.reply_text(
            "🤖 <b>LTB Premium Bot - Welcome!</b>\n\n"
            "✅ You are now registered to receive signals\n\n"
            "<b>Personal Commands:</b>\n"
            "/start - Show this help\n"
            "/pause - Pause your signals\n"
            "/resume - Resume your signals\n"
            "/specialsignals - Toggle Special Signals\n"
            "/closesession - Stop signals & view results\n"
            "/status - Show your status\n\n"
            "<b>Admin Commands (Channel Management):</b>\n"
            "/addchannel [ID] - Add broadcast channel\n"
            "/removechannel [ID] - Remove channel\n"
            "/channels - List broadcast channels\n\n"
            "⏰ <b>Regular Signals:</b> Every 1 minute\n"
            "⭐ <b>Special Signals:</b> Every 2 minutes (when enabled)\n"
            "🎯 <b>Strategy:</b> 20+ Advanced 1M Patterns\n"
            "💎 <b>Payout Range:</b> 80-98%",
            parse_mode='HTML'
        )
    
    async def cmd_pause(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Pause signals for this user"""
        user_id = str(update.effective_user.id)
        
        if user_id not in self.active_users:
            await update.message.reply_text("⚠️ Please use /start first to register")
            return
        
        self.active_users[user_id]['paused'] = True
        await update.message.reply_text("⏸️ Your signals are now paused. Use /resume to continue receiving signals.")
    
    async def cmd_resume(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Resume signals for this user"""
        user_id = str(update.effective_user.id)
        
        if user_id not in self.active_users:
            await update.message.reply_text("⚠️ Please use /start first to register")
            return
        
        self.active_users[user_id]['paused'] = False
        await update.message.reply_text("▶️ Your signals have been resumed. You will now receive signals again!")
    
    async def cmd_addchannel(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Add broadcast channel"""
        if not context.args:
            await update.message.reply_text("Usage: /addchannel <channel_id>\nExample: /addchannel -1001234567890")
            return
        
        channel_id = context.args[0]
        if channel_id not in self.broadcast_channels:
            self.broadcast_channels.append(channel_id)
            await update.message.reply_text(f"✅ Added channel: {channel_id}")
        else:
            await update.message.reply_text(f"⚠️ Channel already exists: {channel_id}")
    
    async def cmd_removechannel(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Remove broadcast channel"""
        if not context.args:
            await update.message.reply_text("Usage: /removechannel <channel_id>")
            return
        
        channel_id = context.args[0]
        if channel_id in self.broadcast_channels:
            self.broadcast_channels.remove(channel_id)
            await update.message.reply_text(f"✅ Removed channel: {channel_id}")
        else:
            await update.message.reply_text(f"⚠️ Channel not found: {channel_id}")
    
    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Show user status"""
        user_id = str(update.effective_user.id)
        
        if user_id not in self.active_users:
            await update.message.reply_text("⚠️ Please use /start first to register")
            return
        
        user_settings = self.active_users[user_id]
        status = "▶️ Active" if not user_settings['paused'] else "⏸️ Paused"
        special = "✅ Enabled" if user_settings['special_signals'] else "❌ Disabled"
        
        msg = f"<b>Your Status</b>\n\n"
        msg += f"Status: {status}\n"
        msg += f"Special Signals: {special}\n"
        msg += f"Active Signals Tracking: {len(self.active_signals)}\n"
        msg += f"\n<b>Bot Info:</b>\n"
        msg += f"Total Active Users: {len(self.active_users)}\n"
        msg += f"Broadcast Channels: {len(self.broadcast_channels)}\n"
        msg += f"Channel Broadcasting: {'✅ Enabled' if self.broadcast_enabled else '❌ Disabled'}\n"
        await update.message.reply_text(msg, parse_mode='HTML')
    
    async def cmd_channels(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List broadcast channels"""
        if not self.broadcast_channels:
            await update.message.reply_text("No broadcast channels configured")
        else:
            msg = "<b>Broadcast Channels:</b>\n\n"
            for ch in self.broadcast_channels:
                msg += f"• {ch}\n"
            await update.message.reply_text(msg, parse_mode='HTML')
    
    async def cmd_closesession(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Close session and send signal results summary"""
        user_id = str(update.effective_user.id)
        
        if user_id not in self.active_users:
            await update.message.reply_text("⚠️ Please use /start first to register")
            return
        
        # Pause the user's signals
        self.active_users[user_id]['paused'] = True
        
        # Get user's signal results
        user_signals = self.user_signal_results.get(user_id, [])
        
        if not user_signals:
            await update.message.reply_text(
                "📊 <b>Session Closed</b>\n\n"
                "⏸️ Your signals have been paused.\n"
                "No signals found in this session.\n\n"
                "Use /start to begin a new session.",
                parse_mode='HTML'
            )
            return
        
        # Calculate statistics
        total_signals = len(user_signals)
        wins = sum(1 for s in user_signals if s.get('result') == '✅ WIN')
        losses = sum(1 for s in user_signals if s.get('result') == '❌ LOSS')
        pending = sum(1 for s in user_signals if s.get('result') is None)
        
        win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
        
        # Build results message
        msg = "╔══════════════════════╗\n"
        msg += "  📊 <b>SESSION RESULTS</b> 📊\n"
        msg += "╚══════════════════════╝\n\n"
        
        msg += f"<b>📈 Summary:</b>\n"
        msg += f"Total Signals: {total_signals}\n"
        msg += f"✅ Wins: {wins}\n"
        msg += f"❌ Losses: {losses}\n"
        msg += f"⏳ Pending: {pending}\n"
        if wins + losses > 0:
            msg += f"📊 Win Rate: {win_rate:.1f}%\n"
        msg += f"\n<b>📋 Signal Details:</b>\n\n"
        
        # List all signals with results
        from datetime import timedelta
        for i, signal in enumerate(user_signals, 1):
            entry_time_utc6 = signal['entry_time'] + timedelta(hours=6)
            entry_time_str = entry_time_utc6.strftime('%H:%M')
            
            result_icon = ""
            if signal.get('result') == '✅ WIN':
                result_icon = "✅"
            elif signal.get('result') == '❌ LOSS':
                result_icon = "❌"
            else:
                result_icon = "⏳"
            
            special_badge = "⭐" if signal.get('is_special') else ""
            
            msg += f"{i}. {result_icon} {special_badge} {signal['asset'].replace('_otc', '').upper()} "
            msg += f"{signal['direction']} @ {entry_time_str}\n"
            
            if signal.get('result'):
                msg += f"   Entry: {signal['entry_price']} → Close: {signal.get('close_price', 'N/A')}\n"
            msg += "\n"
        
        msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += "✅ <b>Results Partial Sent Successfully</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"
        msg += "⏸️ Session closed - signals paused\n"
        msg += "📺 <b>YouTube:</b> Lets_Trade_BD"
        
        # Send the results
        try:
            await update.message.reply_text(msg, parse_mode='HTML')
            logger.info(f"📊 Session closed for user {user_id}: {total_signals} signals, {wins} wins, {losses} losses")
            
            # Clear user's signal results
            self.user_signal_results[user_id] = []
            
        except Exception as e:
            logger.error(f"❌ Error sending session results to {user_id}: {str(e)}")
            await update.message.reply_text("❌ Error sending results. Please try again.")
    
    async def cmd_specialsignals(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Toggle special signals for user"""
        user_id = str(update.effective_user.id)
        
        if user_id not in self.active_users:
            await update.message.reply_text("⚠️ Please use /start first to register")
            return
        
        self.active_users[user_id]['special_signals'] = not self.active_users[user_id]['special_signals']
        status = "✅ ENABLED" if self.active_users[user_id]['special_signals'] else "❌ DISABLED"
        
        await update.message.reply_text(
            f"⭐ <b>Special Signals {status}</b>\n\n"
            f"{'You will now receive 1 powerful special signal every 2 minutes!' if self.active_users[user_id]['special_signals'] else 'Special signals disabled. You will only receive regular 1-minute signals.'}\n\n"
            f"Regular signals: Every 1 minute\n"
            f"Special signals: Every 2 minutes (when enabled)",
            parse_mode='HTML'
        )
    
    async def initialize_telegram(self):
        """Initialize Telegram bot with commands"""
        try:
            self.telegram_bot = Bot(token=self.telegram_bot_token)
            await self.telegram_bot.get_me()
            
            # Initialize application for command handling
            self.telegram_app = Application.builder().token(self.telegram_bot_token).build()
            
            # Add command handlers
            self.telegram_app.add_handler(CommandHandler("start", self.cmd_start))
            self.telegram_app.add_handler(CommandHandler("pause", self.cmd_pause))
            self.telegram_app.add_handler(CommandHandler("resume", self.cmd_resume))
            self.telegram_app.add_handler(CommandHandler("specialsignals", self.cmd_specialsignals))
            self.telegram_app.add_handler(CommandHandler("closesession", self.cmd_closesession))
            self.telegram_app.add_handler(CommandHandler("addchannel", self.cmd_addchannel))
            self.telegram_app.add_handler(CommandHandler("removechannel", self.cmd_removechannel))
            self.telegram_app.add_handler(CommandHandler("status", self.cmd_status))
            self.telegram_app.add_handler(CommandHandler("channels", self.cmd_channels))
            
            # Start the application
            await self.telegram_app.initialize()
            await self.telegram_app.start()
            
            # Start polling in background
            asyncio.create_task(self.telegram_app.updater.start_polling())
            
            logger.info("✅ Telegram bot initialized successfully with commands")
            return True
        except Exception as e:
            logger.error(f"❌ Telegram initialization error: {str(e)}")
            return False
    
    async def get_high_payout_assets(self):
        """Get assets with 80-98% payout"""
        try:
            high_payout_assets = []
            
            logger.info(f"🔍 Scanning all {len(self.all_assets)} pairs for {self.min_payout}-{self.max_payout}% payout...")
            
            for asset in self.all_assets:
                try:
                    payout = await self.client.get_payment(asset)
                    
                    if payout and self.min_payout <= payout <= self.max_payout:
                        high_payout_assets.append({
                            'asset': asset,
                            'payout': payout
                        })
                        logger.info(f"✅ {asset}: {payout}% payout (eligible)")
                    elif payout:
                        logger.debug(f"⏭️ {asset}: {payout}% payout (outside range)")
                    
                    await asyncio.sleep(0.2)
                    
                except Exception as e:
                    logger.debug(f"Could not get payout for {asset}: {str(e)}")
                    continue
            
            if high_payout_assets:
                logger.info(f"📊 Found {len(high_payout_assets)} assets with {self.min_payout}-{self.max_payout}% payout")
                return high_payout_assets
            else:
                logger.warning(f"⚠️ No assets found with {self.min_payout}-{self.max_payout}% payout, using all assets as fallback")
                return [{'asset': a, 'payout': 80} for a in self.all_assets]
                
        except Exception as e:
            logger.error(f"❌ Error getting payouts: {str(e)}")
            return [{'asset': a, 'payout': 80} for a in self.all_assets]
    
    async def get_candles(self, asset, duration=100):
        """Get historical candle data for analysis"""
        try:
            import time
            end_time = int(time.time())
            
            candles = await self.client.get_candles(asset, end_time, duration, self.timeframe)
            
            if not candles:
                return None
                
            df = pd.DataFrame(candles)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.sort_values('time')
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error getting candles for {asset}: {str(e)}")
            return None
    
    def calculate_indicators(self, df):
        """Calculate technical indicators for signal generation"""
        try:
            close = df['close']
            high = df['high']
            low = df['low']
            
            # RSI - Momentum indicator
            rsi = RSIIndicator(close=close, window=14)
            df['rsi'] = rsi.rsi()
            
            # Stochastic Oscillator
            stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
            df['stoch_k'] = stoch.stoch()
            df['stoch_d'] = stoch.stoch_signal()
            
            # EMA - Exponential Moving Averages
            ema_9 = EMAIndicator(close=close, window=9)
            ema_20 = EMAIndicator(close=close, window=20)
            ema_21 = EMAIndicator(close=close, window=21)
            ema_50 = EMAIndicator(close=close, window=50)
            df['ema_9'] = ema_9.ema_indicator()
            df['ema_20'] = ema_20.ema_indicator()
            df['ema_21'] = ema_21.ema_indicator()
            df['ema_50'] = ema_50.ema_indicator()
            
            # SMA - Simple Moving Averages for crossover strategy
            sma_5 = SMAIndicator(close=close, window=5)
            sma_12 = SMAIndicator(close=close, window=12)
            df['sma_5'] = sma_5.sma_indicator()
            df['sma_12'] = sma_12.sma_indicator()
            
            # MACD - Trend indicator
            macd_indicator = MACD(close=close)
            df['macd'] = macd_indicator.macd()
            df['macd_signal'] = macd_indicator.macd_signal()
            df['macd_diff'] = macd_indicator.macd_diff()
            
            # Bollinger Bands - Volatility indicator
            bb = BollingerBands(close=close, window=20, window_dev=2)
            df['bb_upper'] = bb.bollinger_hband()
            df['bb_middle'] = bb.bollinger_mavg()
            df['bb_lower'] = bb.bollinger_lband()
            
            # ADX - Trend strength indicator
            adx_indicator = ADXIndicator(high=high, low=low, close=close, window=14)
            df['adx'] = adx_indicator.adx()
            df['adx_pos'] = adx_indicator.adx_pos()
            df['adx_neg'] = adx_indicator.adx_neg()
            
            # ATR - Average True Range for volatility
            atr = AverageTrueRange(high=high, low=low, close=close, window=14)
            df['atr'] = atr.average_true_range()
            
            # Parabolic SAR - Trend confirmation
            psar = PSARIndicator(high=high, low=low, close=close, step=0.02, max_step=0.2)
            df['psar'] = psar.psar()
            df['psar_up'] = psar.psar_up()
            df['psar_down'] = psar.psar_down()
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error calculating indicators: {str(e)}")
            return None
    
    def get_pattern_name(self, reasons):
        """Determine primary pattern name based on what triggered the signal - SIMPLIFIED"""
        # Check for sniper entry (multi-indicator confluence)
        if any('SNIPER ENTRY' in r for r in reasons):
            return "Sniper Entry Zone"
        
        if any('CONFLUENCE' in r for r in reasons):
            return "Multi-Indicator Confluence"
        
        # Check for EMA crossover patterns
        if any('GOLDEN CROSS' in r for r in reasons):
            return "EMA Golden Cross"
        elif any('DEATH CROSS' in r for r in reasons):
            return "EMA Death Cross"
        elif any('EMA' in r for r in reasons):
            return "EMA Trend Following"
        
        # Check for Bollinger Band
        if any('BOLLINGER' in r for r in reasons):
            return "Bollinger Band Reversal"
        
        # Check for support/resistance
        if any('SUPPORT' in r or 'RESISTANCE' in r for r in reasons):
            return "Support/Resistance Level"
        
        # Check for MACD
        if any('MACD' in r for r in reasons):
            return "MACD Momentum"
        
        # Check for ADX trend
        if any('UPTREND' in r or 'DOWNTREND' in r for r in reasons):
            return "Strong Trend Confirmation"
        
        # Check for RSI
        if any('RSI' in r for r in reasons):
            return "RSI Confirmation"
        
        # Default to trend following
        return "Trend Following Setup"
    
    def generate_signal(self, df, asset, payout=80):
        """Generate trading signal using ONLY PROVEN WINNING PATTERNS"""
        try:
            if df is None or len(df) < 50:
                return None
            
            df = self.calculate_indicators(df)
            
            if df is None:
                return None
            
            last_row = df.iloc[-1]
            prev_row = df.iloc[-2]
            prev_2 = df.iloc[-3]
            current_price = last_row['close']
            
            call_score = 0
            put_score = 0
            reasons = []
            
            # ==================== ONLY 7 PROVEN WINNING PATTERNS ====================
            # Clean, simple, focused on high win-rate setups
            
            # ========== WINNING PATTERN #1: EMA CROSSOVER (PROVEN TREND FOLLOWER) ==========
            # 9/21 EMA Crossover - One of the most reliable trend signals
            ema_9 = EMAIndicator(close=df['close'], window=9).ema_indicator()
            ema_21 = EMAIndicator(close=df['close'], window=21).ema_indicator()
            
            if ema_9.iloc[-1] > ema_21.iloc[-1]:
                if ema_9.iloc[-2] <= ema_21.iloc[-2]:  # Fresh golden cross
                    call_score += 60  # Strong signal
                    reasons.append('🌟 EMA GOLDEN CROSS (9/21)')
                else:
                    call_score += 30  # Trend continuation
                    reasons.append('📈 EMA Bullish Trend')
            elif ema_9.iloc[-1] < ema_21.iloc[-1]:
                if ema_9.iloc[-2] >= ema_21.iloc[-2]:  # Fresh death cross
                    put_score += 60
                    reasons.append('🌟 EMA DEATH CROSS (9/21)')
                else:
                    put_score += 30
                    reasons.append('📉 EMA Bearish Trend')
            
            # ========== WINNING PATTERN #2: STRONG TREND CONFIRMATION (ADX) ==========
            # Only trade when there's a clear trend - avoids choppy markets
            if last_row['adx'] > 25:
                trend_bonus = 40  # Increased bonus for strong trends
                if last_row['adx_pos'] > last_row['adx_neg']:
                    call_score += trend_bonus
                    reasons.append('💪 STRONG UPTREND (ADX > 25)')
                else:
                    put_score += trend_bonus
                    reasons.append('💪 STRONG DOWNTREND (ADX > 25)')
            
            # ========== WINNING PATTERN #3: MACD MOMENTUM ALIGNMENT ==========
            # MACD crossover - confirms momentum
            if last_row['macd_diff'] > 0:
                if prev_row['macd_diff'] <= 0:  # Fresh bullish cross
                    call_score += 45
                    reasons.append('⚡ MACD BULLISH CROSS')
                else:
                    call_score += 20
                    reasons.append('⚡ MACD Bullish')
            elif last_row['macd_diff'] < 0:
                if prev_row['macd_diff'] >= 0:  # Fresh bearish cross
                    put_score += 45
                    reasons.append('⚡ MACD BEARISH CROSS')
                else:
                    put_score += 20
                    reasons.append('⚡ MACD Bearish')
            
            # ========== WINNING PATTERN #4: RSI CONFIRMATION (NOT EXTREMES) ==========
            # RSI trend alignment - confirms the trend direction
            if 40 < last_row['rsi'] < 60:  # Neutral zone with bias
                if last_row['rsi'] > 50 and ema_9.iloc[-1] > ema_21.iloc[-1]:
                    call_score += 25
                    reasons.append('📊 RSI Bullish Confirmation')
                elif last_row['rsi'] < 50 and ema_9.iloc[-1] < ema_21.iloc[-1]:
                    put_score += 25
                    reasons.append('📊 RSI Bearish Confirmation')
            
            # ========== WINNING PATTERN #5: BOLLINGER BAND BOUNCES ==========
            # Price at extremes tends to revert
            if current_price <= last_row['bb_lower'] and last_row['rsi'] < 40:
                call_score += 40
                reasons.append('🎈 BOLLINGER LOWER BOUNCE')
            elif current_price >= last_row['bb_upper'] and last_row['rsi'] > 60:
                put_score += 40
                reasons.append('🎈 BOLLINGER UPPER BOUNCE')
            
            # ========== WINNING PATTERN #6: SUPPORT/RESISTANCE LEVELS ==========
            # Price at key levels
            recent_high = df['high'].tail(20).max()
            recent_low = df['low'].tail(20).min()
            
            if abs(current_price - recent_low) / current_price < 0.001 and ema_9.iloc[-1] > ema_21.iloc[-1]:
                call_score += 35
                reasons.append('🛡️ SUPPORT BOUNCE + TREND')
            elif abs(current_price - recent_high) / current_price < 0.001 and ema_9.iloc[-1] < ema_21.iloc[-1]:
                put_score += 35
                reasons.append('🛡️ RESISTANCE REJECTION + TREND')
            
            # ========== SNIPER ENTRY: MULTI-INDICATOR CONFLUENCE ==========
            # When 3+ indicators perfectly align - highest win rate
            strong_buy_signals = sum([
                1 if ema_9.iloc[-1] > ema_21.iloc[-1] else 0,
                1 if last_row['adx'] > 25 and last_row['adx_pos'] > last_row['adx_neg'] else 0,
                1 if last_row['macd_diff'] > 0 else 0,
                1 if last_row['rsi'] > 50 and last_row['rsi'] < 70 else 0,
                1 if last_row['ema_20'] > last_row['ema_50'] else 0
            ])
            
            strong_sell_signals = sum([
                1 if ema_9.iloc[-1] < ema_21.iloc[-1] else 0,
                1 if last_row['adx'] > 25 and last_row['adx_pos'] < last_row['adx_neg'] else 0,
                1 if last_row['macd_diff'] < 0 else 0,
                1 if last_row['rsi'] < 50 and last_row['rsi'] > 30 else 0,
                1 if last_row['ema_20'] < last_row['ema_50'] else 0
            ])
            
            # SNIPER ENTRY BONUS
            if strong_buy_signals >= 4:
                call_score += 70  # Massive bonus for perfect confluence
                reasons.append('🎯🎯 SNIPER ENTRY - MULTI-INDICATOR CONFLUENCE!')
            elif strong_buy_signals >= 3:
                call_score += 40
                reasons.append('🎯 STRONG CONFLUENCE (3+ Indicators)')
                
            if strong_sell_signals >= 4:
                put_score += 70
                reasons.append('🎯🎯 SNIPER ENTRY - MULTI-INDICATOR CONFLUENCE!')
            elif strong_sell_signals >= 3:
                put_score += 40
                reasons.append('🎯 STRONG CONFLUENCE (3+ Indicators)')
            
            # Determine signal direction - RAISED THRESHOLD TO 75 FOR HIGH QUALITY
            if call_score > put_score and call_score >= 75:
                signal = 'CALL'
                final_score = call_score
                pattern_name = self.get_pattern_name(reasons)
            elif put_score > call_score and put_score >= 75:
                signal = 'PUT'
                final_score = put_score
                pattern_name = self.get_pattern_name(reasons)
            else:
                return None  # No signal if threshold not met
            
            # Calculate entry and targets
            # Entry time is at the next full minute
            from datetime import timedelta
            now = datetime.now()
            # Round up to next full minute
            entry_time = (now + timedelta(minutes=1)).replace(second=0, microsecond=0)
            entry_price = current_price
            
            if signal == 'CALL':
                stop_loss = entry_price - (entry_price * 0.015)
                take_profit = entry_price + (entry_price * 0.025)
            else:
                stop_loss = entry_price + (entry_price * 0.015)
                take_profit = entry_price - (entry_price * 0.025)
            
            risk_reward = abs(take_profit - entry_price) / abs(entry_price - stop_loss)
            
            # Boost score with payout
            payout_boost = (payout - 80) * 2 if payout > 80 else 0
            final_score = min(final_score + payout_boost, 100)
            
            # Calculate composite quality score for better signal selection
            # This combines signal strength, payout, and market health
            quality_score = self.calculate_quality_score(
                signal_score=final_score,
                payout=payout,
                adx=last_row['adx'],
                atr=last_row['atr'],
                avg_atr=df['atr'].tail(20).mean(),
                num_reasons=len(reasons),
                strong_signals=strong_buy_signals if signal == 'CALL' else strong_sell_signals
            )
            
            return {
                'asset': asset,
                'direction': signal,
                'entry_price': round(entry_price, 5),
                'entry_time': entry_time,
                'stop_loss': round(stop_loss, 5),
                'take_profit': round(take_profit, 5),
                'confidence': round(final_score, 1),
                'risk_reward': round(risk_reward, 2),
                'timestamp': datetime.now(),
                'reasons': reasons,
                'timeframe': '1M',
                'expiry': '1M',
                'rsi': round(last_row['rsi'], 2),
                'macd': round(last_row['macd_diff'], 5),
                'payout': payout,
                'score': final_score,
                'pattern': pattern_name,
                'quality_score': round(quality_score, 2)
            }
            
        except Exception as e:
            logger.error(f"❌ Error generating signal for {asset}: {str(e)}")
            return None
    
    def calculate_quality_score(self, signal_score, payout, adx, atr, avg_atr, num_reasons, strong_signals):
        """
        Calculate composite quality score to rank signals across different pairs
        Returns: Quality score (0-100) - higher is better
        """
        # Base score from signal strength (40% weight)
        quality = signal_score * 0.4
        
        # Payout contribution (30% weight) - prefer high payouts
        payout_score = ((payout - 80) / 18) * 100  # Normalize 80-98% to 0-100
        quality += payout_score * 0.3
        
        # Trend strength from ADX (15% weight) - prefer strong trends over choppy markets
        if adx > 40:
            trend_score = 100
        elif adx > 30:
            trend_score = 80
        elif adx > 25:
            trend_score = 60
        elif adx > 20:
            trend_score = 40
        else:
            trend_score = 20  # Weak/choppy market
        quality += trend_score * 0.15
        
        # Volatility health (10% weight) - prefer good volatility, not too low or too high
        volatility_ratio = atr / avg_atr if avg_atr > 0 else 1
        if 1.0 <= volatility_ratio <= 1.5:
            volatility_score = 100  # Optimal volatility
        elif 0.8 <= volatility_ratio < 1.0 or 1.5 < volatility_ratio <= 2.0:
            volatility_score = 70  # Acceptable
        else:
            volatility_score = 40  # Too low or too high
        quality += volatility_score * 0.1
        
        # Multi-indicator confirmation (5% weight)
        confirmation_score = min(num_reasons * 10, 100)
        quality += confirmation_score * 0.05
        
        # Bonus for multi-signal confirmation (extra points)
        if strong_signals >= 3:
            quality += 10
        elif strong_signals >= 4:
            quality += 20
        
        return min(quality, 100)
    
    async def check_signal_results(self):
        """Check and send results for expired signals"""
        if not self.active_signals:
            return
        
        from datetime import timedelta
        now = datetime.now()
        completed_signals = []
        
        for signal in self.active_signals:
            # Check if signal has expired
            if now >= signal['expiry_time']:
                try:
                    # Get current candle data
                    import time
                    end_time = int(time.time())
                    candles = await self.client.get_candles(signal['asset'], end_time, 2, 60)
                    
                    if candles and len(candles) > 0:
                        current_price = candles[-1]['close']
                        entry_price = signal['entry_price']
                        
                        # Determine WIN or LOSS
                        if signal['direction'] == 'CALL':
                            result = '✅ WIN' if current_price > entry_price else '❌ LOSS'
                        else:  # PUT
                            result = '✅ WIN' if current_price < entry_price else '❌ LOSS'
                        
                        # Send result message
                        result_time = signal['expiry_time'] + timedelta(hours=6)
                        result_emoji = '✅' if 'WIN' in result else '❌'
                        result_msg = f"""
╔══════════════════╗
  {result_emoji} <b>SIGNAL RESULT</b> {result_emoji}
╚══════════════════╝

💎 <b>PAIR:</b> {signal['asset'].replace('_otc', '').upper()}
📈 <b>DIRECTION:</b> {signal['direction']}

💵 <b>ENTRY:</b> {entry_price}
💵 <b>CLOSE:</b> {round(current_price, 5)}

⏰ <b>TIME:</b> {result_time.strftime('%H:%M:%S')} UTC+6

<b>{result}</b>

━━━━━━━━━━━━━━━━━━
📺 <b>YouTube:</b> Lets_Trade_BD
                        """
                        
                        # Send result to all active users and update their signal results
                        for user_id, user_settings in self.active_users.items():
                            if not user_settings.get('paused', False):
                                try:
                                    await self.telegram_bot.send_message(
                                        chat_id=user_id,
                                        text=result_msg.strip(),
                                        parse_mode='HTML'
                                    )
                                    
                                    # Update result for this user's signal
                                    if user_id in self.user_signal_results:
                                        for user_signal in self.user_signal_results[user_id]:
                                            if (user_signal['asset'] == signal['asset'] and 
                                                user_signal['direction'] == signal['direction'] and
                                                user_signal['entry_price'] == signal['entry_price'] and
                                                user_signal['result'] is None):
                                                user_signal['result'] = result
                                                user_signal['close_price'] = round(current_price, 5)
                                                break
                                except Exception as e:
                                    logger.error(f"❌ Failed to send result to user {user_id}: {str(e)}")
                        
                        # Broadcast result to channels if enabled
                        if self.broadcast_enabled and self.broadcast_channels:
                            for channel_id in self.broadcast_channels:
                                try:
                                    await self.telegram_bot.send_message(
                                        chat_id=channel_id,
                                        text=result_msg.strip(),
                                        parse_mode='HTML'
                                    )
                                except Exception as e:
                                    logger.error(f"❌ Failed to broadcast result to {channel_id}: {str(e)}")
                        
                        logger.info(f"📊 Result sent: {signal['asset']} {signal['direction']} - {result}")
                        completed_signals.append(signal)
                        
                except Exception as e:
                    logger.error(f"❌ Error checking result for {signal['asset']}: {str(e)}")
                    completed_signals.append(signal)
        
        # Remove completed signals
        for signal in completed_signals:
            self.active_signals.remove(signal)
    
    async def send_telegram_signal(self, signal, is_special=False):
        """Send formatted signal to all active users and broadcast channels"""
        try:
            from datetime import timedelta
            
            direction_emoji = "🟢" if signal['direction'] == 'CALL' else "🔴"
            special_badge = "⭐ <b>SPECIAL SIGNAL</b> ⭐\n" if is_special else ""
            
            # Add UTC+6 timezone offset
            entry_time_utc6 = signal['entry_time'] + timedelta(hours=6)
            entry_time_str = entry_time_utc6.strftime('%H:%M:%S')
            
            # Get pattern name if available
            pattern_info = f"📊 <b>PATTERN:</b> {signal.get('pattern', 'Multi-Pattern')}\n" if signal.get('pattern') else ""
            
            caption = f"""
╔══════════════════╗
  {direction_emoji} <b>LTB PREMIUM BOT</b> {direction_emoji}
╚══════════════════╝
{special_badge}
💎 <b>PAIR:</b> {signal['asset'].replace('_otc', '').upper()}
💰 <b>PAYOUT:</b> {signal['payout']}%

⏰ <b>TIME:</b> {entry_time_str} UTC+6
⌛ <b>EXPIRY:</b> {signal['expiry']}

📈 <b>DIRECTION:</b> {signal['direction']}
💵 <b>PRICE:</b> {signal['entry_price']}

🔥 <b>STRENGTH:</b> {signal['confidence']}%
{pattern_info}
━━━━━━━━━━━━━━━━━━
📺 <b>YouTube:</b> Lets_Trade_BD
            """
            
            sent_count = 0
            
            # Send to all active individual users
            for user_id, user_settings in self.active_users.items():
                # Skip if user is paused
                if user_settings.get('paused', False):
                    continue
                
                # For special signals, only send to users who have it enabled
                if is_special and not user_settings.get('special_signals', False):
                    continue
                
                try:
                    await self.telegram_bot.send_message(
                        chat_id=user_id,
                        text=caption.strip(),
                        parse_mode='HTML'
                    )
                    sent_count += 1
                    logger.info(f"📤 Sent to user: {user_settings.get('username', user_id)}")
                    
                    # Track signal for this user
                    if user_id not in self.user_signal_results:
                        self.user_signal_results[user_id] = []
                    self.user_signal_results[user_id].append({
                        'asset': signal['asset'],
                        'direction': signal['direction'],
                        'entry_price': signal['entry_price'],
                        'payout': signal['payout'],
                        'entry_time': signal['entry_time'],
                        'expiry_time': signal.get('expiry_time'),
                        'is_special': is_special,
                        'result': None  # Will be updated when checked
                    })
                except Exception as e:
                    logger.error(f"❌ Failed to send to user {user_id}: {str(e)}")
            
            # Broadcast to channels if enabled
            if self.broadcast_enabled and self.broadcast_channels:
                for channel_id in self.broadcast_channels:
                    try:
                        await self.telegram_bot.send_message(
                            chat_id=channel_id,
                            text=caption.strip(),
                            parse_mode='HTML'
                        )
                        sent_count += 1
                        logger.info(f"📡 Broadcasted to channel: {channel_id}")
                    except Exception as e:
                        logger.error(f"❌ Failed to broadcast to {channel_id}: {str(e)}")
            
            signal_type = "SPECIAL" if is_special else "REGULAR"
            logger.info(f"✅ {signal_type} Signal sent to {sent_count} recipients: {signal['asset']} {signal['direction']} @ {signal['payout']}% (Score: {signal['score']})")
            return True
            
        except TelegramError as e:
            logger.error(f"❌ Telegram error: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"❌ Error sending signal: {str(e)}")
            return False
    
    async def scan_markets(self):
        """Scan markets and send ALL signals with 90-98% payout (or best available)"""
        logger.info("🔍 Scanning markets for 90-98% VERY HIGH payout signals...")
        
        # Get assets with specified payout range
        high_payout_assets = await self.get_high_payout_assets()
        
        if not high_payout_assets:
            logger.warning("⚠️ No assets available for scanning")
            return
        
        all_signals = []
        in_payout_range_count = 0
        
        # Scan all high payout assets
        for asset_info in high_payout_assets:
            try:
                asset = asset_info['asset']
                payout = asset_info['payout']
                
                # Track if payout is in target range
                if 90 <= payout <= 98:
                    in_payout_range_count += 1
                
                df = await self.get_candles(asset)
                
                if df is not None:
                    signal = self.generate_signal(df, asset, payout)
                    
                    if signal:
                        signal['df'] = df  # Store dataframe for chart generation
                        all_signals.append(signal)
                        logger.info(f"📊 {asset}: {signal['direction']} @ {payout}% | Score: {signal['score']} | Quality: {signal['quality_score']}")
                
                await asyncio.sleep(0.3)
                
            except Exception as e:
                logger.error(f"❌ Error scanning {asset}: {str(e)}")
                continue
        
        # Send only ONE best signal using quality_score ranking
        if all_signals:
            # Filter out pairs that were sent recently (cooldown period)
            from datetime import timedelta
            now = datetime.now()
            available_signals = []
            
            for signal in all_signals:
                pair = signal['asset']
                last_send = self.pair_last_send_time.get(pair)
                
                if last_send:
                    time_since_send = (now - last_send).total_seconds() / 60  # in minutes
                    if time_since_send < self.pair_cooldown_minutes:
                        logger.info(f"⏭️ Skipping {pair} - sent {int(time_since_send)} min ago (cooldown: {self.pair_cooldown_minutes} min)")
                        continue
                
                available_signals.append(signal)
            
            if not available_signals:
                logger.info(f"⏸️ All {len(all_signals)} pairs are in cooldown. Waiting for next cycle...")
                return
            
            # Sort by quality_score (comprehensive ranking across all pairs)
            available_signals.sort(key=lambda x: x['quality_score'], reverse=True)
            best_signal = available_signals[0]
            
            logger.info(f"🏆 Selected BEST from {len(available_signals)} available signals (filtered {len(all_signals) - len(available_signals)} in cooldown)")
            logger.info(f"   Quality Score: {best_signal['quality_score']}, Signal Score: {best_signal['score']}, Payout: {best_signal['payout']}%")
            
            # Check if we already sent this signal recently
            signal_key = f"{best_signal['asset']}_{best_signal['direction']}_{best_signal['entry_time'].strftime('%Y%m%d%H%M')}"
            
            if signal_key not in self.signal_history:
                from datetime import timedelta
                logger.info(f"🏆 BEST SIGNAL: {best_signal['asset']} {best_signal['direction']} @ {best_signal['payout']}% (Score: {best_signal['score']})")
                
                # Wait until 20 seconds before entry time
                now = datetime.now()
                send_time = best_signal['entry_time'] - timedelta(seconds=20)
                wait_seconds = (send_time - now).total_seconds()
                
                if wait_seconds > 0:
                    logger.info(f"⏳ Waiting {int(wait_seconds)}s to send signal at optimal time...")
                    await asyncio.sleep(wait_seconds)
                
                await self.send_telegram_signal(best_signal)
                
                # Track when this pair was sent (for cooldown)
                self.pair_last_send_time[best_signal['asset']] = datetime.now()
                logger.info(f"⏱️ {best_signal['asset']} cooldown started ({self.pair_cooldown_minutes} min)")
                
                # Track signal for result checking
                self.active_signals.append({
                    'asset': best_signal['asset'],
                    'direction': best_signal['direction'],
                    'entry_price': best_signal['entry_price'],
                    'entry_time': best_signal['entry_time'],
                    'expiry_time': best_signal['entry_time'] + timedelta(minutes=1)
                })
                
                self.signal_history.append(signal_key)
                logger.info(f"✅ Sent 1 premium signal")
            else:
                logger.info(f"⏭️ Best signal already sent recently, skipping")
            
            # Cleanup history
            if len(self.signal_history) > 100:
                self.signal_history = self.signal_history[-100:]
        else:
            logger.info("📊 No strong signals found in this cycle")
    
    async def scan_for_special_signal(self):
        """Scan markets for special high-quality signal (every 2 minutes)"""
        logger.info("⭐ Scanning markets for SPECIAL SIGNAL (higher quality threshold)...")
        
        # Get assets with specified payout range
        high_payout_assets = await self.get_high_payout_assets()
        
        if not high_payout_assets:
            logger.warning("⚠️ No assets available for scanning")
            return
        
        all_signals = []
        
        # Scan all high payout assets
        for asset_info in high_payout_assets:
            try:
                asset = asset_info['asset']
                payout = asset_info['payout']
                
                df = await self.get_candles(asset)
                
                if df is not None:
                    signal = self.generate_signal(df, asset, payout)
                    
                    # Only consider signals with higher confidence for special signals
                    if signal and signal['score'] >= 70:
                        signal['df'] = df
                        all_signals.append(signal)
                        logger.info(f"⭐ {asset}: {signal['direction']} @ {payout}% | Score: {signal['score']} | Quality: {signal['quality_score']}")
                
                await asyncio.sleep(0.3)
                
            except Exception as e:
                logger.error(f"❌ Error scanning {asset}: {str(e)}")
                continue
        
        # Send only ONE best special signal using quality_score
        if all_signals:
            # Filter out pairs that were sent recently (cooldown period)
            from datetime import timedelta
            now = datetime.now()
            available_signals = []
            
            for signal in all_signals:
                pair = signal['asset']
                last_send = self.pair_last_send_time.get(pair)
                
                if last_send:
                    time_since_send = (now - last_send).total_seconds() / 60  # in minutes
                    if time_since_send < self.pair_cooldown_minutes:
                        logger.info(f"⏭️ Skipping {pair} for SPECIAL - sent {int(time_since_send)} min ago (cooldown: {self.pair_cooldown_minutes} min)")
                        continue
                
                available_signals.append(signal)
            
            if not available_signals:
                logger.info(f"⏸️ All {len(all_signals)} special signals are in cooldown. Waiting for next cycle...")
                return
            
            # Sort by quality_score (comprehensive ranking)
            available_signals.sort(key=lambda x: x['quality_score'], reverse=True)
            best_signal = available_signals[0]
            
            logger.info(f"⭐ Selected BEST SPECIAL from {len(available_signals)} available signals (filtered {len(all_signals) - len(available_signals)} in cooldown)")
            logger.info(f"   Quality Score: {best_signal['quality_score']}, Signal Score: {best_signal['score']}, Payout: {best_signal['payout']}%")
            
            # Check if we already sent this signal recently
            signal_key = f"{best_signal['asset']}_{best_signal['direction']}_{best_signal['entry_time'].strftime('%Y%m%d%H%M')}"
            
            if signal_key not in self.special_signal_history:
                from datetime import timedelta
                logger.info(f"⭐⭐⭐ SPECIAL SIGNAL: {best_signal['asset']} {best_signal['direction']} @ {best_signal['payout']}% (Score: {best_signal['score']})")
                
                # Wait until 20 seconds before entry time
                now = datetime.now()
                send_time = best_signal['entry_time'] - timedelta(seconds=20)
                wait_seconds = (send_time - now).total_seconds()
                
                if wait_seconds > 0:
                    logger.info(f"⏳ Waiting {int(wait_seconds)}s to send special signal at optimal time...")
                    await asyncio.sleep(wait_seconds)
                
                await self.send_telegram_signal(best_signal, is_special=True)
                
                # Track when this pair was sent (for cooldown)
                self.pair_last_send_time[best_signal['asset']] = datetime.now()
                logger.info(f"⏱️ {best_signal['asset']} cooldown started ({self.pair_cooldown_minutes} min)")
                
                # Track signal for result checking
                self.active_signals.append({
                    'asset': best_signal['asset'],
                    'direction': best_signal['direction'],
                    'entry_price': best_signal['entry_price'],
                    'entry_time': best_signal['entry_time'],
                    'expiry_time': best_signal['entry_time'] + timedelta(minutes=1)
                })
                
                self.special_signal_history.append(signal_key)
                logger.info(f"✅ Sent 1 SPECIAL signal")
            else:
                logger.info(f"⏭️ Best special signal already sent recently, skipping")
            
            # Cleanup history
            if len(self.special_signal_history) > 100:
                self.special_signal_history = self.special_signal_history[-100:]
        else:
            logger.info("⭐ No high-quality signals found for special signal")
    
    async def run(self):
        """Main bot loop"""
        logger.info("🚀 Starting Quotex Signals Bot...")
        
        if not await self.connect_quotex():
            logger.error("❌ Failed to connect to Quotex. Exiting...")
            return
        
        if not await self.initialize_telegram():
            logger.error("❌ Failed to initialize Telegram. Exiting...")
            return
        
        logger.info("✅ Bot is running!")
        logger.info("📊 Monitoring 16 markets: USD/BDT, USD/INR, USD/MXN, USD/NGN, USD/ARS, USD/BRL, USD/COP, USD/IDR, USD/PHP, USD/PKR, USD/DZD, NZD/JPY, GBP/NZD, NZD/CAD, Pfizer, Microsoft")
        logger.info("⏰ Regular Signals: Every 1 minute")
        logger.info("⭐ Special Signals: Every 2 minutes (users can enable via /specialsignals)")
        logger.info("🎯 Strategy: 35+ INSTITUTIONAL-GRADE Advanced Patterns")
        logger.info("💎 Payout Range: 80-98%")
        logger.info(f"🔄 Pair Rotation: {self.pair_cooldown_minutes} min cooldown per pair (ensures different pairs)")
        logger.info("🏆 POWER FEATURES: Hidden Divergence, Volume Profile, Volatility Squeeze, Multi-Indicator Confluence")
        logger.info("👥 Users can register by sending /start to the bot")
        
        while True:
            try:
                # Check for signal results first
                await self.check_signal_results()
                
                # Increment counter
                self.signal_counter += 1
                
                # Send regular signal every minute
                await self.scan_markets()
                
                # Send special signal every 2 minutes (on even counts)
                if self.signal_counter % 2 == 0:
                    await self.scan_for_special_signal()
                
                logger.info("⏳ Waiting 1 minute before next scan...")
                await asyncio.sleep(60)
                
            except KeyboardInterrupt:
                logger.info("🛑 Bot stopped by user")
                break
            except Exception as e:
                logger.error(f"❌ Error in main loop: {str(e)}")
                await asyncio.sleep(10)


if __name__ == "__main__":
    bot = QuotexSignalsBot()
    asyncio.run(bot.run())
