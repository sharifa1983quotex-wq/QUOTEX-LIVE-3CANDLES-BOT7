import asyncio
import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from pyquotex.stable_api import Quotex
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import EMAIndicator, MACD, ADXIndicator, SMAIndicator, PSARIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO

load_dotenv(override=False)

# UTC+6 timezone
UTC_PLUS_6 = timezone(timedelta(hours=6))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QuotexSignalsBot:
    def __init__(self, signal_callback=None, result_callback=None):
        self.quotex_email = os.getenv('QUOTEX_EMAIL')
        self.quotex_password = os.getenv('QUOTEX_PASSWORD')
        
        if not all([self.quotex_email, self.quotex_password]):
            raise ValueError("Missing required environment variables. Please check your .env file.")
        
        self.client = None
        self.signal_callback = signal_callback
        self.result_callback = result_callback
        self.latest_signal = None
        self.all_assets = ['USDARS_otc', 'USDBRL_otc', 'USDMXN_otc', 'NZDJPY_otc', 'USDCAD_otc']
        self.timeframe = 60
        self.signal_history = []
        self.special_signal_history = []
        self.min_payout = 80
        self.max_payout = 98
        self.active_signals = []
        self.signal_counter = 0
        self.pair_last_send_time = {}
        self.pair_cooldown_minutes = 3
        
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
    
    async def get_current_price(self, asset):
        """Get current price for an asset"""
        try:
            df = await self.get_candles(asset, duration=5)
            if df is not None and len(df) > 0:
                return df.iloc[-1]['close']
            return None
        except Exception as e:
            logger.error(f"❌ Error getting current price for {asset}: {str(e)}")
            return None
    
    async def check_signal_results(self):
        """Check results of active signals and update with close prices"""
        now = datetime.now(UTC_PLUS_6)
        signals_to_remove = []
        
        for i, signal in enumerate(self.active_signals):
            expiry_time = signal.get('expiry_time')
            if expiry_time and now >= expiry_time:
                asset = signal['asset']
                entry_price = signal['entry_price']
                direction = signal['direction']
                
                close_price = await self.get_current_price(asset)
                
                if close_price:
                    if direction == 'CALL':
                        result = 'WIN' if close_price > entry_price else 'LOSS'
                    else:
                        result = 'WIN' if close_price < entry_price else 'LOSS'
                    
                    signal['close_price'] = close_price
                    signal['result'] = result
                    
                    logger.info(f"📊 Signal Result: {asset} {direction} - {result}")
                    logger.info(f"   Entry: {entry_price} | Close: {close_price}")
                    
                    # Call the callback to notify app about result
                    if self.result_callback:
                        try:
                            if asyncio.iscoroutinefunction(self.result_callback):
                                await self.result_callback(signal)
                            else:
                                self.result_callback(signal)
                        except Exception as e:
                            logger.error(f"❌ Error calling result_callback: {str(e)}")
                    
                    # Only mark for removal if we successfully got the close price
                    signals_to_remove.append(i)
                else:
                    logger.warning(f"⚠️ Failed to get close price for {asset}, will retry next cycle")
        
        # Remove processed signals in reverse order to maintain indices
        for idx in reversed(signals_to_remove):
            self.active_signals.pop(idx)
    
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
        
        if candle_range > 0 and lower_wick > body * 2 and upper_wick < body * 0.3 and last['close'] > last['open']:
            patterns['hammer'] = 35
        
        if candle_range > 0 and upper_wick > body * 2 and lower_wick < body * 0.3 and last['close'] < last['open']:
            patterns['shooting_star'] = 35
        
        if (prev['close'] < prev['open'] and
            last['close'] > last['open'] and
            last['open'] <= prev['close'] and
            last['close'] >= prev['open']):
            patterns['bullish_engulfing'] = 40
        
        if (prev['close'] > prev['open'] and
            last['close'] < last['open'] and
            last['open'] >= prev['close'] and
            last['close'] <= prev['open']):
            patterns['bearish_engulfing'] = 40
        
        if body < candle_range * 0.1 and candle_range > 0:
            patterns['doji'] = 15
        
        if candle_range > 0 and lower_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bull'] = 30
        
        if candle_range > 0 and upper_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bear'] = 30
        
        if (prev_2['close'] > prev_2['open'] and
            prev['close'] > prev['open'] and
            last['close'] > last['open'] and
            prev['close'] > prev_2['close'] and
            last['close'] > prev['close']):
            patterns['three_white_soldiers'] = 45
        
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
                
                if (curr['close'] < curr['open'] and
                    next_candle['close'] > next_candle['open'] and
                    next_candle['close'] > curr['high']):
                    
                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bullish_ob'] = 55
                        order_blocks['strength'] = 2
                    else:
                        order_blocks['bullish_ob'] = 45
                        order_blocks['strength'] = 1
                    break
                
                if (curr['close'] > curr['open'] and
                    next_candle['close'] < next_candle['open'] and
                    next_candle['close'] < curr['low']):
                    
                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bearish_ob'] = 55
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
        
        if prev_2['high'] < curr['low']:
            gap_size = (curr['low'] - prev_2['high']) / prev_2['high']
            if gap_size > 0.0005:
                fvg['bullish_fvg'] = 35
        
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
        
        recent_high = recent_highs.max()
        if current_price > recent_high * 1.0003:
            bos['bullish_bos'] = 45
        
        recent_low = recent_lows.min()
        if current_price < recent_low * 0.9997:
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
        
        recent_10 = df.tail(10)
        highs = recent_10['high'].values
        lows = recent_10['low'].values
        
        if len(lows) >= 3:
            equal_lows = [l for l in lows[:-1] if abs(l - lows[-2]) / lows[-2] < 0.001]
            
            if len(equal_lows) >= 2:
                min_eq_low = min(equal_lows)
                
                wick_below = curr['low'] < min_eq_low
                strong_reversal = curr['close'] > curr['open'] and curr['close'] > prev['high']
                long_lower_wick = (min(curr['open'], curr['close']) - curr['low']) > (curr['high'] - curr['low']) * 0.4
                
                if wick_below and strong_reversal:
                    liquidity['buy_liquidity_grab'] = 65
                    liquidity['stop_hunt'] = True
                elif wick_below and long_lower_wick and curr['close'] > curr['open']:
                    liquidity['buy_liquidity_grab'] = 55
                    liquidity['stop_hunt'] = True
        
        if len(highs) >= 3:
            equal_highs = [h for h in highs[:-1] if abs(h - highs[-2]) / highs[-2] < 0.001]
            
            if len(equal_highs) >= 2:
                max_eq_high = max(equal_highs)
                
                wick_above = curr['high'] > max_eq_high
                strong_reversal = curr['close'] < curr['open'] and curr['close'] < prev['low']
                long_upper_wick = (curr['high'] - max(curr['open'], curr['close'])) > (curr['high'] - curr['low']) * 0.4
                
                if wick_above and strong_reversal:
                    liquidity['sell_liquidity_grab'] = 65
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
        
        recent_data = df.tail(15)
        pivot_highs = recent_data.nlargest(3, 'high')['high'].mean()
        pivot_lows = recent_data.nsmallest(3, 'low')['low'].mean()
        
        if prev_price < pivot_highs and curr_price > pivot_highs:
            sr_flip['resistance_to_support'] = 35
        
        if prev_price > pivot_lows and curr_price < pivot_lows:
            sr_flip['support_to_resistance'] = 35
        
        return sr_flip
    
    def detect_power_of_three(self, df):
        """Detect Power of Three pattern: Accumulation → Manipulation → Expansion"""
        pot = {'bullish_pot': 0, 'bearish_pot': 0}
        
        if len(df) < 10:
            return pot
        
        recent = df.tail(10)
        
        volatility = recent['high'] - recent['low']
        avg_volatility = volatility.mean()
        
        last_3 = df.tail(3)
        
        if (volatility.iloc[-4:-1].mean() < avg_volatility * 0.7 and
            last_3.iloc[1]['low'] < last_3.iloc[0]['low'] and
            last_3.iloc[2]['close'] > last_3.iloc[0]['high']):
            pot['bullish_pot'] = 55
        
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
        
        if curr_range > avg_range * 2:
            if curr['close'] > curr['open']:
                inst['bullish_inst'] = 40
            else:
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
        
        if (prev['close'] < recent_low and
            curr['close'] > prev['open'] and
            curr['close'] > recent_low):
            trap['bullish_trap'] = 40
        
        if (prev['close'] > recent_high and
            curr['close'] < prev['open'] and
            curr['close'] < recent_high):
            trap['bearish_trap'] = 40
        
        return trap
    
    def detect_exhaustion_patterns(self, df):
        """Detect M1/M2 and W1/W2 exhaustion patterns"""
        exhaustion = {
            'm1': 0, 'm2': 0,
            'w1': 0, 'w2': 0,
            'pattern_type': None
        }
        
        if len(df) < 25:
            return exhaustion
        
        recent = df.tail(25)
        curr = df.iloc[-1]
        
        highs = []
        lows = []
        
        for i in range(2, len(recent) - 2):
            if (recent.iloc[i]['high'] > recent.iloc[i-1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i-2]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i+2]['high']):
                highs.append((i, recent.iloc[i]['high']))
            
            if (recent.iloc[i]['low'] < recent.iloc[i-1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i-2]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i+2]['low']):
                lows.append((i, recent.iloc[i]['low']))
        
        if len(highs) >= 2 and len(lows) >= 1:
            if highs[-1][1] < highs[-2][1]:
                if curr['close'] > recent.iloc[0]['close']:
                    exhaustion['m1'] = 50
                    exhaustion['pattern_type'] = 'M1'
                    
                    if len(highs) >= 3:
                        if highs[-2][1] < highs[-3][1]:
                            if curr['close'] < curr['open']:
                                exhaustion['m2'] = 65
                                exhaustion['pattern_type'] = 'M2'
        
        if len(lows) >= 2 and len(highs) >= 1:
            if lows[-1][1] > lows[-2][1]:
                if curr['close'] < recent.iloc[0]['close']:
                    exhaustion['w1'] = 50
                    exhaustion['pattern_type'] = 'W1'
                    
                    if len(lows) >= 3:
                        if lows[-2][1] > lows[-3][1]:
                            if curr['close'] > curr['open']:
                                exhaustion['w2'] = 65
                                exhaustion['pattern_type'] = 'W2'
        
        return exhaustion
    
    def detect_hidden_divergence(self, df):
        """Detect HIDDEN divergences - More powerful continuation signals"""
        divergence = {
            'hidden_bullish': 0,
            'hidden_bearish': 0,
            'strength': 0
        }
        
        if len(df) < 30:
            return divergence
        
        recent = df.tail(30)
        
        price_lows = []
        price_highs = []
        
        for i in range(3, len(recent) - 3):
            if (recent.iloc[i]['low'] < recent.iloc[i-1]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i-2]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+1]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+2]['low']):
                price_lows.append((i, recent.iloc[i]['low'], recent.iloc[i]['rsi']))
            
            if (recent.iloc[i]['high'] > recent.iloc[i-1]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i-2]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+1]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+2]['high']):
                price_highs.append((i, recent.iloc[i]['high'], recent.iloc[i]['rsi']))
        
        if len(price_lows) >= 2:
            if (price_lows[-1][1] > price_lows[-2][1] and
                price_lows[-1][2] < price_lows[-2][2]):
                divergence['hidden_bullish'] = 70
                divergence['strength'] = 2
        
        if len(price_highs) >= 2:
            if (price_highs[-1][1] < price_highs[-2][1] and
                price_highs[-1][2] > price_highs[-2][2]):
                divergence['hidden_bearish'] = 70
                divergence['strength'] = 2
        
        return divergence
    
    def detect_volume_profile(self, df):
        """Advanced Volume Profile Analysis - Find high volume nodes"""
        profile = {
            'volume_support': 0,
            'volume_resistance': 0,
            'volume_breakout': 0
        }
        
        if len(df) < 50:
            return profile
        
        recent = df.tail(50)
        curr_price = df.iloc[-1]['close']
        
        price_bins = 20
        price_min = recent['low'].min()
        price_max = recent['high'].max()
        bin_size = (price_max - price_min) / price_bins
        
        if bin_size == 0:
            return profile
        
        volume_at_price = {}
        
        for _, row in recent.iterrows():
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
        
        if volume_at_price:
            max_volume = max(volume_at_price.values())
            avg_volume = sum(volume_at_price.values()) / len(volume_at_price)
            
            curr_bin = int((curr_price - price_min) / bin_size)
            if curr_bin >= price_bins:
                curr_bin = price_bins - 1
            if curr_bin < 0:
                curr_bin = 0
            
            for bin_idx in range(0, curr_bin):
                if bin_idx in volume_at_price:
                    if volume_at_price[bin_idx] > avg_volume * 1.5:
                        profile['volume_support'] = 55
                        break
            
            for bin_idx in range(curr_bin + 1, price_bins):
                if bin_idx in volume_at_price:
                    if volume_at_price[bin_idx] > avg_volume * 1.5:
                        profile['volume_resistance'] = 55
                        break
            
            if curr_bin in volume_at_price:
                if volume_at_price[curr_bin] > avg_volume * 2:
                    profile['volume_breakout'] = 65
        
        return profile
    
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
            
            rsi = RSIIndicator(close=close, window=14)
            df['rsi'] = rsi.rsi()
            
            stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
            df['stoch_k'] = stoch.stoch()
            df['stoch_d'] = stoch.stoch_signal()
            
            ema_9 = EMAIndicator(close=close, window=9)
            ema_20 = EMAIndicator(close=close, window=20)
            ema_21 = EMAIndicator(close=close, window=21)
            ema_50 = EMAIndicator(close=close, window=50)
            df['ema_9'] = ema_9.ema_indicator()
            df['ema_20'] = ema_20.ema_indicator()
            df['ema_21'] = ema_21.ema_indicator()
            df['ema_50'] = ema_50.ema_indicator()
            
            sma_5 = SMAIndicator(close=close, window=5)
            sma_12 = SMAIndicator(close=close, window=12)
            df['sma_5'] = sma_5.sma_indicator()
            df['sma_12'] = sma_12.sma_indicator()
            
            macd_indicator = MACD(close=close)
            df['macd'] = macd_indicator.macd()
            df['macd_signal'] = macd_indicator.macd_signal()
            df['macd_diff'] = macd_indicator.macd_diff()
            
            bb = BollingerBands(close=close, window=20, window_dev=2)
            df['bb_upper'] = bb.bollinger_hband()
            df['bb_middle'] = bb.bollinger_mavg()
            df['bb_lower'] = bb.bollinger_lband()
            
            adx_indicator = ADXIndicator(high=high, low=low, close=close, window=14)
            df['adx'] = adx_indicator.adx()
            df['adx_pos'] = adx_indicator.adx_pos()
            df['adx_neg'] = adx_indicator.adx_neg()
            
            atr = AverageTrueRange(high=high, low=low, close=close, window=14)
            df['atr'] = atr.average_true_range()
            
            psar = PSARIndicator(high=high, low=low, close=close, step=0.02, max_step=0.2)
            df['psar'] = psar.psar()
            df['psar_up'] = psar.psar_up()
            df['psar_down'] = psar.psar_down()
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error calculating indicators: {str(e)}")
            return None
    
    def get_pattern_name(self, reasons):
        """Determine primary pattern name based on what triggered the signal"""
        if any('SNIPER ENTRY' in r for r in reasons):
            return "Sniper Entry Zone"
        
        if any('CONFLUENCE' in r for r in reasons):
            return "Multi-Indicator Confluence"
        
        if any('GOLDEN CROSS' in r for r in reasons):
            return "EMA Golden Cross"
        elif any('DEATH CROSS' in r for r in reasons):
            return "EMA Death Cross"
        elif any('EMA' in r for r in reasons):
            return "EMA Trend Following"
        
        if any('BOLLINGER' in r for r in reasons):
            return "Bollinger Band Reversal"
        
        if any('SUPPORT' in r or 'RESISTANCE' in r for r in reasons):
            return "Support/Resistance Level"
        
        if any('MACD' in r for r in reasons):
            return "MACD Momentum"
        
        if any('UPTREND' in r or 'DOWNTREND' in r for r in reasons):
            return "Strong Trend Confirmation"
        
        if any('RSI' in r for r in reasons):
            return "RSI Confirmation"
        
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
            
            ema_9 = EMAIndicator(close=df['close'], window=9).ema_indicator()
            ema_21 = EMAIndicator(close=df['close'], window=21).ema_indicator()
            
            if ema_9.iloc[-1] > ema_21.iloc[-1]:
                if ema_9.iloc[-2] <= ema_21.iloc[-2]:
                    call_score += 60
                    reasons.append('🌟 EMA GOLDEN CROSS (9/21)')
                else:
                    call_score += 30
                    reasons.append('📈 EMA Bullish Trend')
            elif ema_9.iloc[-1] < ema_21.iloc[-1]:
                if ema_9.iloc[-2] >= ema_21.iloc[-2]:
                    put_score += 60
                    reasons.append('🌟 EMA DEATH CROSS (9/21)')
                else:
                    put_score += 30
                    reasons.append('📉 EMA Bearish Trend')
            
            if last_row['adx'] > 25:
                trend_bonus = 40
                if last_row['adx_pos'] > last_row['adx_neg']:
                    call_score += trend_bonus
                    reasons.append('💪 STRONG UPTREND (ADX > 25)')
                else:
                    put_score += trend_bonus
                    reasons.append('💪 STRONG DOWNTREND (ADX > 25)')
            
            if last_row['macd_diff'] > 0:
                if prev_row['macd_diff'] <= 0:
                    call_score += 45
                    reasons.append('⚡ MACD BULLISH CROSS')
                else:
                    call_score += 20
                    reasons.append('⚡ MACD Bullish')
            elif last_row['macd_diff'] < 0:
                if prev_row['macd_diff'] >= 0:
                    put_score += 45
                    reasons.append('⚡ MACD BEARISH CROSS')
                else:
                    put_score += 20
                    reasons.append('⚡ MACD Bearish')
            
            if 40 < last_row['rsi'] < 60:
                if last_row['rsi'] > 50 and ema_9.iloc[-1] > ema_21.iloc[-1]:
                    call_score += 25
                    reasons.append('📊 RSI Bullish Confirmation')
                elif last_row['rsi'] < 50 and ema_9.iloc[-1] < ema_21.iloc[-1]:
                    put_score += 25
                    reasons.append('📊 RSI Bearish Confirmation')
            
            if current_price <= last_row['bb_lower'] and last_row['rsi'] < 40:
                call_score += 40
                reasons.append('🎈 BOLLINGER LOWER BOUNCE')
            elif current_price >= last_row['bb_upper'] and last_row['rsi'] > 60:
                put_score += 40
                reasons.append('🎈 BOLLINGER UPPER BOUNCE')
            
            recent_high = df['high'].tail(20).max()
            recent_low = df['low'].tail(20).min()
            
            if abs(current_price - recent_low) / current_price < 0.001 and ema_9.iloc[-1] > ema_21.iloc[-1]:
                call_score += 35
                reasons.append('🛡️ SUPPORT BOUNCE + TREND')
            elif abs(current_price - recent_high) / current_price < 0.001 and ema_9.iloc[-1] < ema_21.iloc[-1]:
                put_score += 35
                reasons.append('🛡️ RESISTANCE REJECTION + TREND')
            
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
            
            if strong_buy_signals >= 4:
                call_score += 70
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
            
            if call_score > put_score and call_score >= 75:
                signal = 'CALL'
                final_score = call_score
                pattern_name = self.get_pattern_name(reasons)
            elif put_score > call_score and put_score >= 75:
                signal = 'PUT'
                final_score = put_score
                pattern_name = self.get_pattern_name(reasons)
            else:
                return None
            
            now = datetime.now(UTC_PLUS_6)
            entry_time = (now + timedelta(minutes=1)).replace(second=0, microsecond=0)
            entry_price = current_price
            
            if signal == 'CALL':
                stop_loss = entry_price - (entry_price * 0.015)
                take_profit = entry_price + (entry_price * 0.025)
            else:
                stop_loss = entry_price + (entry_price * 0.015)
                take_profit = entry_price - (entry_price * 0.025)
            
            risk_reward = abs(take_profit - entry_price) / abs(entry_price - stop_loss)
            
            payout_boost = (payout - 80) * 2 if payout > 80 else 0
            final_score = min(final_score + payout_boost, 100)
            
            quality_score = (final_score * 0.4) + (payout * 0.6)
            
            return {
                'asset': asset,
                'direction': signal,
                'entry_price': round(entry_price, 5),
                'stop_loss': round(stop_loss, 5),
                'take_profit': round(take_profit, 5),
                'risk_reward': round(risk_reward, 2),
                'confidence': int(final_score),
                'score': int(final_score),
                'quality_score': round(quality_score, 2),
                'payout': payout,
                'reasons': reasons,
                'pattern': pattern_name,
                'entry_time': entry_time,
                'expiry': '1 min',
                'timestamp': datetime.now(UTC_PLUS_6).isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Error generating signal for {asset}: {str(e)}")
            return None
    
    async def scan_markets(self):
        """Scan markets and send signals via callback"""
        logger.info("🔍 Scanning markets for high-quality signals...")
        
        high_payout_assets = await self.get_high_payout_assets()
        
        if not high_payout_assets:
            logger.warning("⚠️ No assets available for scanning")
            return
        
        all_signals = []
        
        for asset_info in high_payout_assets:
            try:
                asset = asset_info['asset']
                payout = asset_info['payout']
                
                df = await self.get_candles(asset)
                
                if df is not None:
                    signal = self.generate_signal(df, asset, payout)
                    
                    if signal:
                        all_signals.append(signal)
                        logger.info(f"📊 {asset}: {signal['direction']} @ {payout}% | Score: {signal['score']} | Quality: {signal['quality_score']}")
                
                await asyncio.sleep(0.3)
                
            except Exception as e:
                logger.error(f"❌ Error scanning {asset}: {str(e)}")
                continue
        
        if all_signals:
            now = datetime.now(UTC_PLUS_6)
            available_signals = []
            
            for signal in all_signals:
                pair = signal['asset']
                last_send = self.pair_last_send_time.get(pair)
                
                if last_send:
                    time_since_send = (now - last_send).total_seconds() / 60
                    if time_since_send < self.pair_cooldown_minutes:
                        logger.info(f"⏭️ Skipping {pair} - sent {int(time_since_send)} min ago (cooldown: {self.pair_cooldown_minutes} min)")
                        continue
                
                available_signals.append(signal)
            
            if not available_signals:
                logger.info(f"⏸️ All {len(all_signals)} pairs are in cooldown. Waiting for next cycle...")
                return
            
            available_signals.sort(key=lambda x: x['quality_score'], reverse=True)
            best_signal = available_signals[0]
            
            logger.info(f"🏆 Selected BEST from {len(available_signals)} available signals")
            logger.info(f"   Quality Score: {best_signal['quality_score']}, Signal Score: {best_signal['score']}, Payout: {best_signal['payout']}%")
            
            signal_key = f"{best_signal['asset']}_{best_signal['direction']}_{best_signal['entry_time'].strftime('%Y%m%d%H%M')}"
            
            if signal_key not in self.signal_history:
                logger.info(f"🏆 BEST SIGNAL: {best_signal['asset']} {best_signal['direction']} @ {best_signal['payout']}% (Score: {best_signal['score']})")
                
                now = datetime.now(UTC_PLUS_6)
                send_time = best_signal['entry_time'] - timedelta(seconds=20)
                wait_seconds = (send_time - now).total_seconds()
                
                if wait_seconds > 0:
                    logger.info(f"⏳ Waiting {int(wait_seconds)}s to send signal at optimal time...")
                    await asyncio.sleep(wait_seconds)
                
                self.latest_signal = best_signal
                
                if self.signal_callback:
                    try:
                        # Create a JSON-serializable copy of the signal
                        signal_copy = best_signal.copy()
                        if 'entry_time' in signal_copy and hasattr(signal_copy['entry_time'], 'isoformat'):
                            signal_copy['entry_time'] = signal_copy['entry_time'].isoformat()
                        
                        if asyncio.iscoroutinefunction(self.signal_callback):
                            await self.signal_callback(signal_copy, is_special=False)
                        else:
                            self.signal_callback(signal_copy, is_special=False)
                    except Exception as e:
                        logger.error(f"❌ Error calling signal_callback: {str(e)}")
                
                self.pair_last_send_time[best_signal['asset']] = datetime.now(UTC_PLUS_6)
                logger.info(f"⏱️ {best_signal['asset']} cooldown started ({self.pair_cooldown_minutes} min)")
                
                self.active_signals.append({
                    'id': f"{best_signal['asset']}_{best_signal['timestamp']}",
                    'asset': best_signal['asset'],
                    'direction': best_signal['direction'],
                    'entry_price': best_signal['entry_price'],
                    'entry_time': best_signal['entry_time'],
                    'expiry_time': best_signal['entry_time'] + timedelta(minutes=1),
                    'timestamp': best_signal['timestamp']
                })
                
                self.signal_history.append(signal_key)
                logger.info(f"✅ Sent 1 premium signal")
            else:
                logger.info(f"⏭️ Best signal already sent recently, skipping")
            
            if len(self.signal_history) > 100:
                self.signal_history = self.signal_history[-100:]
        else:
            logger.info("📊 No strong signals found in this cycle")
    
    async def scan_for_special_signal(self):
        """Scan markets for special high-quality signal"""
        logger.info("⭐ Scanning markets for SPECIAL SIGNAL...")
        
        high_payout_assets = await self.get_high_payout_assets()
        
        if not high_payout_assets:
            logger.warning("⚠️ No assets available for scanning")
            return
        
        all_signals = []
        
        for asset_info in high_payout_assets:
            try:
                asset = asset_info['asset']
                payout = asset_info['payout']
                
                df = await self.get_candles(asset)
                
                if df is not None:
                    signal = self.generate_signal(df, asset, payout)
                    
                    if signal and signal['score'] >= 70:
                        all_signals.append(signal)
                        logger.info(f"⭐ {asset}: {signal['direction']} @ {payout}% | Score: {signal['score']} | Quality: {signal['quality_score']}")
                
                await asyncio.sleep(0.3)
                
            except Exception as e:
                logger.error(f"❌ Error scanning {asset}: {str(e)}")
                continue
        
        if all_signals:
            now = datetime.now(UTC_PLUS_6)
            available_signals = []
            
            for signal in all_signals:
                pair = signal['asset']
                last_send = self.pair_last_send_time.get(pair)
                
                if last_send:
                    time_since_send = (now - last_send).total_seconds() / 60
                    if time_since_send < self.pair_cooldown_minutes:
                        logger.info(f"⏭️ Skipping {pair} for SPECIAL - sent {int(time_since_send)} min ago")
                        continue
                
                available_signals.append(signal)
            
            if not available_signals:
                logger.info(f"⏸️ All {len(all_signals)} special signals are in cooldown.")
                return
            
            available_signals.sort(key=lambda x: x['quality_score'], reverse=True)
            best_signal = available_signals[0]
            
            logger.info(f"⭐ Selected BEST SPECIAL from {len(available_signals)} available signals")
            
            signal_key = f"{best_signal['asset']}_{best_signal['direction']}_{best_signal['entry_time'].strftime('%Y%m%d%H%M')}"
            
            if signal_key not in self.special_signal_history:
                logger.info(f"⭐⭐⭐ SPECIAL SIGNAL: {best_signal['asset']} {best_signal['direction']} @ {best_signal['payout']}%")
                
                now = datetime.now(UTC_PLUS_6)
                send_time = best_signal['entry_time'] - timedelta(seconds=20)
                wait_seconds = (send_time - now).total_seconds()
                
                if wait_seconds > 0:
                    logger.info(f"⏳ Waiting {int(wait_seconds)}s to send special signal...")
                    await asyncio.sleep(wait_seconds)
                
                self.latest_signal = best_signal
                
                if self.signal_callback:
                    try:
                        # Create a JSON-serializable copy of the signal
                        signal_copy = best_signal.copy()
                        if 'entry_time' in signal_copy and hasattr(signal_copy['entry_time'], 'isoformat'):
                            signal_copy['entry_time'] = signal_copy['entry_time'].isoformat()
                        
                        if asyncio.iscoroutinefunction(self.signal_callback):
                            await self.signal_callback(signal_copy, is_special=True)
                        else:
                            self.signal_callback(signal_copy, is_special=True)
                    except Exception as e:
                        logger.error(f"❌ Error calling signal_callback: {str(e)}")
                
                self.pair_last_send_time[best_signal['asset']] = datetime.now(UTC_PLUS_6)
                
                self.active_signals.append({
                    'id': f"{best_signal['asset']}_{best_signal['timestamp']}",
                    'asset': best_signal['asset'],
                    'direction': best_signal['direction'],
                    'entry_price': best_signal['entry_price'],
                    'entry_time': best_signal['entry_time'],
                    'expiry_time': best_signal['entry_time'] + timedelta(minutes=1),
                    'timestamp': best_signal['timestamp']
                })
                
                self.special_signal_history.append(signal_key)
                logger.info(f"✅ Sent 1 SPECIAL signal")
            else:
                logger.info(f"⏭️ Best special signal already sent recently")
            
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
        
        logger.info("✅ Bot is running!")
        logger.info("📊 Monitoring markets for trading signals")
        logger.info("⏰ Regular Signals: Every 1 minute")
        logger.info("⭐ Special Signals: Every 2 minutes")
        logger.info("🎯 Strategy: Multi-Indicator Confluence Analysis")
        logger.info("💎 Payout Range: 80-98%")
        logger.info(f"🔄 Pair Rotation: {self.pair_cooldown_minutes} min cooldown per pair")
        
        self.running = True
        
        while self.running:
            try:
                await self.check_signal_results()
                
                self.signal_counter += 1
                
                await self.scan_markets()
                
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
