/*
 * This file is part of Cleanflight and Betaflight.
 *
 * Cleanflight and Betaflight are free software. You can redistribute
 * this software and/or modify this software under the terms of the
 * GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option)
 * any later version.
 *
 * Cleanflight and Betaflight are distributed in the hope that they
 * will be useful, but WITHOUT ANY WARRANTY; without even the implied
 * warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this software.
 *
 * If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "drivers/time.h"

#include "fc/rc_controls.h"

#ifdef USE_RC_SMOOTHING_FILTER
#define RC_SMOOTHING_AUTO_FACTOR_MIN 0
#define RC_SMOOTHING_AUTO_FACTOR_MAX 250
#endif

typedef struct feedforwardData_s {
    float prevRcCommand[XYZ_AXIS_COUNT];
    float prevRcCommandDeltaAbs[XYZ_AXIS_COUNT];
    float prevSetpoint[XYZ_AXIS_COUNT];
    float prevSetpointSpeed[XYZ_AXIS_COUNT];
    float prevSetpointSpeedDelta[XYZ_AXIS_COUNT];
    bool isPrevPacketDuplicate[XYZ_AXIS_COUNT];
    float prevRxInterval[XYZ_AXIS_COUNT];
    pt1Filter_t filterSetpointSpeed[XYZ_AXIS_COUNT];
    pt1Filter_t filterSetpointDelta[XYZ_AXIS_COUNT];
} feedforwardData_t;

void processRcCommand(void);
float getSetpointRate(int axis);
float getRawSetpoint(int axis);
float getRawThrottle(void);
uint32_t getRcFrameCount(void);
timeUs_t getRcFrameTimeUs(void);
float getRcDeflection(int axis);
float getRcDeflectionRaw(int axis);
float getRcDeflectionAbs(int axis);
bool isYawFromAutopilot(void);
float getMaxRcDeflectionAbs(void);
void updateRcCommands(void);
void resetYawAxis(void);
void initRcProcessing(void);
bool isMotorsReversed(void);
rcSmoothingFilter_t *getRcSmoothingData(void);

float getMaxRcRate(int axis);
float getFeedforward(int axis);

void updateRcRefreshRate(timeUs_t currentTimeUs, bool rxReceivingSignal);
// The raw rate setpoint, deg/s, a roll, pitch or yaw channel (normalized as
// rcData) commands: rawSetpoint without the autopilot or camera-angle mix.
float rcStickSetpoint(int axis, float channel);
float rcThrottleCommand(float channel);
float getCurrentRxRateHz(void);
bool getRxRateValid(void);
