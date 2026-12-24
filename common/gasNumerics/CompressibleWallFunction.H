#pragma once

#include "OpenFoamWallFunctions.cuh"

#if defined(__CUDACC__)
#define UGKP_COMPRESSIBLE_WALL_HD __host__ __device__ inline
#else
#define UGKP_COMPRESSIBLE_WALL_HD inline
#endif

class CompressibleWallFunction
{
    using Real = GpuReal;

public:
    struct Input
    {
        Real slipSpeed;
        Real inverseDistance;
        Real referenceDensity;
        Real viscosity;
        Real conductivity;
        Real cp;
        Real turbulentPrandtl;
        Real kappa;
        Real E;
        Real wallTemperature;
        Real cellTemperature;
        Real thermalYPlus;
        bool prescribedWallTemperature;
    };

    struct Result
    {
        ugkpwall::SpaldingWallState momentum{};
        ugkpwall::JayatillekeThermalTransport thermal{};
        Real wallTemperature = Real(0);
        Real recoveryRise = Real(0);
        Real residual = Real(0);
    };

private:
    struct SpaldingMoments
    {
        Real distance;
        Real slope;
        Real velocityMoment;
    };

    struct Profile
    {
        Real innerSpeedPlus;
        Real distancePlus;
        Real conductiveDistancePlus;
        Real outerResistance;
        Real thermalResistancePlus;
        Real recoveryRise;
        Real wallTemperature;
        Real energyDrive;
        Real innerTemperatureRatio;
    };

    UGKP_COMPRESSIBLE_WALL_HD static SpaldingMoments moments(const Real speedPlus, const Input& in)
    {
        const Real x = in.kappa*speedPlus;
        Real remainder, derivative, moment;
        if (x < Real(1))
        {
            Real derivativeTerm = x*x*x/Real(6);
            remainder = derivative = moment = Real(0);
            for (int order = 4; order <= 15; ++order)
            {
                const Real term = derivativeTerm*x/Real(order);
                remainder += term;
                derivative += derivativeTerm;
                moment += term*Real(order)/Real(order + 1);
                derivativeTerm = term;
            }
        }
        else
        {
            const Real x2 = x*x;
            const Real exponential = expm1(x);
            remainder = exponential - x - x2*(Real(0.5) + x/Real(6));
            derivative = exponential - x - Real(0.5)*x2;
            moment = ((x - Real(1))*exponential + x
                - x2*(Real(0.5) + x*(Real(1)/Real(3) + x/Real(8))))/x;
        }
        return {speedPlus + remainder/in.E, Real(1) + in.kappa*derivative/in.E,
            speedPlus*(Real(0.5)*speedPlus + moment/in.E)};
    }

    UGKP_COMPRESSIBLE_WALL_HD static Real thermalTransitionSpeed(const Input& in, const int iterations,
        const Real tolerance)
    {
        Real lower = Real(0), upper = in.thermalYPlus;
        Real speed = ugkpwall::minimum(upper, log(Real(1) + in.E*upper)/in.kappa);
        for (int i = 0; i < iterations; ++i)
        {
            const auto state = moments(speed, in);
            const Real residual = state.distance - in.thermalYPlus;
            if (fabs(residual) <= tolerance*in.thermalYPlus)
                break;
            if (residual > Real(0)) upper = speed;
            else lower = speed;
            const Real candidate = speed - residual/state.slope;
            const Real next = candidate > lower && candidate < upper
                ? candidate : lower + Real(0.5)*(upper - lower);
            if (next == speed) break;
            speed = next;
        }
        return speed;
    }

    struct Trial
    {
        Real speedPlus{};
        Profile layer{};
        Real residual{};
        Real innerResidual{};

        UGKP_COMPRESSIBLE_WALL_HD Real largestResidual() const
        {
            return fabs(residual) >= fabs(innerResidual) ? residual : innerResidual;
        }
    };

    struct RootBracket
    {
        Real lower, upper, lowerResidual, upperResidual;
        int previousSide = 0;

        UGKP_COMPRESSIBLE_WALL_HD Real next() const
        {
            const Real fraction = -lowerResidual/(upperResidual-lowerResidual);
            const Real candidate = lower + fraction*(upper-lower);
            return candidate > lower && candidate < upper
                ? candidate : lower + Real(0.5)*(upper-lower);
        }

        // Pegasus interpolation reweights the retained endpoint only
        // after consecutive trials on the same side of the bracket.
        UGKP_COMPRESSIBLE_WALL_HD void update(const Real value, const Real residual)
        {
            const int side = residual > Real(0) ? 1 : -1;
            if (side > 0)
            {
                upper = value;
                if (side == previousSide) lowerResidual *= upperResidual/(upperResidual+residual);
                upperResidual = residual;
            }
            else
            {
                lower = value;
                if (side == previousSide) upperResidual *= lowerResidual/(lowerResidual+residual);
                lowerResidual = residual;
            }
            previousSide = side;
        }
    };

    UGKP_COMPRESSIBLE_WALL_HD static Profile outerProfile(const Input& in, const Real pr,
        const Real speedPlus, const Real transformed, const Real distance,
        const Real thermalSpeed, const SpaldingMoments& transition)
    {
        const Real outerSpeed = speedPlus - thermalSpeed;
        const Real outerDistance = distance - in.thermalYPlus;
        const Real densityFactor = (transformed-thermalSpeed)/outerSpeed;
        const Real prandtlRatio = in.turbulentPrandtl/pr;
        const Real interfaceConductivity = prandtlRatio
            + densityFactor*(in.kappa*in.thermalYPlus-prandtlRatio);
        const Real relativeIncrease = in.kappa*densityFactor*outerDistance/interfaceConductivity;
        const Real logMeanFactor = relativeIncrease == Real(0)
            ? Real(1) : log1p(relativeIncrease)/relativeIncrease;
        const Real molecularFraction = (prandtlRatio/interfaceConductivity)*logMeanFactor;
        const Real outerConductiveDistance = outerDistance*molecularFraction;
        const Real conductiveDistance = molecularFraction >= Real(0.5)
            ? distance - outerDistance*(Real(1)-molecularFraction)
            : in.thermalYPlus + outerConductiveDistance;
        const Real outerResistance = pr*outerConductiveDistance;
        const Real resistance = pr*conductiveDistance;
        const Real uTau = in.slipSpeed/speedPlus;
        const Real kineticScale = (uTau/in.cp)*uTau;
        const Real innerRecovery = kineticScale*pr*transition.velocityMoment;
        const Real outerRecovery = kineticScale*(speedPlus+thermalSpeed)*Real(0.5)*outerResistance;
        const Real recovery = innerRecovery + outerRecovery;
        const Real temperature = in.prescribedWallTemperature
            ? in.wallTemperature : in.cellTemperature+recovery;
        const Real drive = in.prescribedWallTemperature
            ? (in.cellTemperature-in.wallTemperature)+recovery : Real(0);
        const Real innerTemperature = (in.cellTemperature+outerRecovery
            - drive*(outerResistance/resistance))/temperature;
        return {thermalSpeed, distance, conductiveDistance, outerResistance,
            resistance, recovery, temperature, drive, innerTemperature};
    }

    UGKP_COMPRESSIBLE_WALL_HD static Real transformedSpeed(const Input& in, const Profile& layer,
        const Real edgeSpeedPlus)
    {
        const Real interval = edgeSpeedPlus - layer.innerSpeedPlus;
        if (interval == Real(0)) return edgeSpeedPlus;

        const Real leftRoot = sqrt(layer.innerTemperatureRatio);
        const Real edgeTheta = in.cellTemperature/layer.wallTemperature;
        const Real rightRoot = sqrt(edgeTheta);
        const Real rootSum = leftRoot + rightRoot;
        const Real uTau = in.slipSpeed/edgeSpeedPlus;
        const Real curvatureTimesInterval = Real(0.5)*layer.outerResistance
            *(uTau/in.cp)*(uTau/layer.wallTemperature);
        // Integral of inverse sqrt of a quadratic temperature. Use the
        // half angle so no nearly equal endpoint products are subtracted.
        const Real height = interval/rootSum;
        const Real r2 = curvatureTimesInterval*(height/rootSum);
        // atan(r)/r = 1 - r^2/3 + O(r^4/5). Truncate only below roundoff.
        if (r2*r2 <= Real(4)*GPU_REAL_EPSILON)
            return layer.innerSpeedPlus + Real(2)*height*(Real(1)-r2/Real(3));
        const Real r = sqrt(r2);
        return layer.innerSpeedPlus + Real(2)*height*(atan(r)/r);
    }

    UGKP_COMPRESSIBLE_WALL_HD static Real wallDensity(const Input& in, const Profile& layer)
    {
        return in.prescribedWallTemperature ? in.referenceDensity
            : in.referenceDensity*(in.cellTemperature/layer.wallTemperature);
    }

    UGKP_COMPRESSIBLE_WALL_HD static Trial molecularTrial(const Input& in, const Real pr,
        const Real speed, const Real referenceReynolds, const SpaldingMoments& state)
    {
        const Real uTau = in.slipSpeed/speed;
        const Real recovery = (uTau/in.cp)*uTau*pr*state.velocityMoment;
        const Real wall = in.prescribedWallTemperature ? in.wallTemperature : in.cellTemperature + recovery;
        const Real drive = in.prescribedWallTemperature
            ? (in.cellTemperature - in.wallTemperature) + recovery : Real(0);
        const Real y = (referenceReynolds/speed)
            *(in.prescribedWallTemperature ? Real(1) : in.cellTemperature/wall);
        const Real residual = state.distance/y - Real(1);
        return {speed,{speed,y,y,Real(0),pr*y,recovery,wall,drive,in.cellTemperature/wall},residual,Real(0)};
    }

    UGKP_COMPRESSIBLE_WALL_HD static Trial outerTrial(const Input& in, const Real pr,
        const Real transformed, const Real thermalSpeed, const SpaldingMoments& transition,
        const Real referenceReynolds, const Real transitionRecovery,
        const int maximumIterations, const Real tolerance)
    {
        const Real remainder = moments(transformed,in).distance-transformed
            + (in.thermalYPlus-transition.distance);
        if (in.prescribedWallTemperature)
        {
            const Real rootReynolds = sqrt(referenceReynolds);
            const Real scaledRemainder = (Real(0.5)*remainder)/rootReynolds;
            const Real speed = rootReynolds/(hypot(Real(1),scaledRemainder)+scaledRemainder);
            if (speed <= thermalSpeed)
                return {Real(0),{},(transformed-thermalSpeed)/transformed,Real(0)};
            const auto layer = outerProfile(in,pr,speed,transformed,speed+remainder,thermalSpeed,transition);
            const Real residual = (transformed-transformedSpeed(in,layer,speed))/transformed;
            return {speed,layer,residual,Real(0)};
        }

        // At fixed transformed coordinate the density equation can have
        // two roots. The transition value cannot rule out an interior
        // root. Instead solve the velocity transformation first. Adiabatic
        // recovery gives T <= Tw, hence thermalSpeed <= u+ <= transformed.
        const Real span = transformed - thermalSpeed;
        const Real nominal = sqrt(in.cellTemperature/(in.cellTemperature+transitionRecovery));
        RootBracket vel{thermalSpeed, transformed, -span, span*(Real(1)/nominal-Real(1))};
        Real speed = thermalSpeed + nominal*span;
        Profile layer{};
        Real velocityResidual = Real(0);
        for (int j = 0; j < maximumIterations; ++j)
        {
            if (speed <= thermalSpeed) speed = transformed;
            layer = outerProfile(in,pr,speed,transformed,speed+remainder,thermalSpeed,transition);
            velocityResidual = transformedSpeed(in,layer,speed)-transformed;
            // Reserve part of the existing error budget for this inner solve.
            if (fabs(velocityResidual) <= tolerance*transformed*Real(0.125)
                || j+1 == maximumIterations) break;
            vel.update(speed,velocityResidual);
            const Real next = vel.next();
            if (next == vel.lower || next == vel.upper) break;
            speed = next;
        }
        const Real densityResidual = ((speed/referenceReynolds)*layer.distancePlus)
            *(layer.wallTemperature/in.cellTemperature)-Real(1);
        return {speed,layer,densityResidual,-velocityResidual/transformed};
    }

    UGKP_COMPRESSIBLE_WALL_HD static Trial solve(const Input& in, const Real pr,
        const Real referenceReynolds, const int maximumIterations, const Real tolerance)
    {
        const Real thermalSpeed = thermalTransitionSpeed(in,maximumIterations,tolerance);
        const auto transition = moments(thermalSpeed,in);
        const auto interfaceTrial = molecularTrial(in,pr,thermalSpeed,referenceReynolds,transition);
        const Real transitionRecovery = interfaceTrial.layer.recoveryRise;
        if (fabs(interfaceTrial.residual) <= tolerance)
            return interfaceTrial;
        if (interfaceTrial.residual > Real(0))
        {
            // The molecular branch solves D(u)[u + b M(u)/u] = Re,
            // where M' = u D'. D >= u and M >= u^2/2 bound the root.
            const Real b = in.prescribedWallTemperature ? Real(0)
                : ((in.slipSpeed/in.cp)*(in.slipSpeed/in.cellTemperature))*pr;
            Real lower = Real(0), upper = thermalSpeed;
            Real speed = ugkpwall::minimum(upper,sqrt(referenceReynolds/(Real(1)+Real(0.5)*b)));
            auto terminal = interfaceTrial;
            for (int i = 0; i < maximumIterations; ++i)
            {
                const auto state = moments(speed,in);
                const auto candidate = molecularTrial(in,pr,speed,referenceReynolds,state);
                if (fabs(candidate.residual) < fabs(terminal.residual)) terminal = candidate;
                if (fabs(terminal.residual) <= tolerance) break;
                if (candidate.residual > Real(0)) upper = speed; else lower = speed;
                const Real m = state.velocityMoment/speed;
                const Real slope = state.slope*(speed + b*m)
                    + state.distance*(Real(1)+b*(state.slope-m/speed));
                const Real next = speed - candidate.residual*(referenceReynolds/slope);
                const Real safe = next > lower && next < upper
                    ? next : lower+Real(0.5)*(upper-lower);
                if (speed == safe) break;
                speed = safe;
            }
            return terminal;
        }

        const Real upper = ugkpwall::maximum(Real(4),
            log(referenceReynolds/thermalSpeed)+log(Real(2)*in.E))/in.kappa;
        auto terminal = interfaceTrial;
        // Interpolate the adiabatic density closure in log coordinates
        // to compensate for exponential growth of Spalding distance.
        // The stopping test always uses both original relative residuals.
        const Real lo = in.prescribedWallTemperature ? interfaceTrial.residual
            : log(transition.distance/interfaceTrial.layer.distancePlus);
        const Real hi = in.prescribedWallTemperature ? (upper-thermalSpeed)/upper
            : log((Real(2)*upper/thermalSpeed)*(Real(1)+transitionRecovery/in.cellTemperature));
        RootBracket bounds{thermalSpeed,upper,lo,hi};
        for (int i = 0; i < maximumIterations && fabs(terminal.largestResidual()) > tolerance; ++i)
        {
            const Real transformed = bounds.next();
            if (transformed == bounds.lower || transformed == bounds.upper) break;
            const auto candidate = outerTrial(in,pr,transformed,thermalSpeed,transition,
                referenceReynolds,transitionRecovery,maximumIterations,tolerance);
            if (!std::isfinite(candidate.residual) || !std::isfinite(candidate.innerResidual)) return {};
            if (candidate.speedPlus > Real(0)
                && fabs(candidate.largestResidual()) < fabs(terminal.largestResidual()))
                terminal = candidate;
            bounds.update(transformed,in.prescribedWallTemperature ? candidate.residual
                : log(((candidate.speedPlus/referenceReynolds)*candidate.layer.distancePlus)
                    *(candidate.layer.wallTemperature/in.cellTemperature)));
        }
        return terminal;
    }

public:
    UGKP_COMPRESSIBLE_WALL_HD static Result evaluate(const Input& in, const int maximumIterations,
        const Real tolerance)
    {
        const Real positiveInputs[] = {in.inverseDistance, in.referenceDensity, in.viscosity,
            in.conductivity, in.cp, in.turbulentPrandtl, in.kappa, in.E,
            in.cellTemperature, in.thermalYPlus, tolerance};
        for (const Real value : positiveInputs)
            if (!std::isfinite(value) || value <= Real(0)) return {};
        if (!std::isfinite(in.slipSpeed) || in.slipSpeed < Real(0)
            || (in.prescribedWallTemperature && (!std::isfinite(in.wallTemperature)
                || in.wallTemperature <= Real(0))) || maximumIterations < 1)
            return {};

        const Real initialWallTemperature = in.prescribedWallTemperature
            ? in.wallTemperature : in.cellTemperature;
        if (in.slipSpeed == Real(0))
        {
            const Real flux = in.conductivity*in.inverseDistance
                *(in.cellTemperature - initialWallTemperature);
            return {{}, {in.conductivity, std::isfinite(flux), flux},
                initialWallTemperature, Real(0), Real(0)};
        }

        const Real pr = in.viscosity*in.cp/in.conductivity;
        const Real referenceReynolds = in.referenceDensity*in.slipSpeed
            /(in.viscosity*in.inverseDistance);
        if (!std::isfinite(pr) || !std::isfinite(referenceReynolds)
            || pr <= Real(0) || referenceReynolds <= Real(0)) return {};
        const auto terminal = solve(in,pr,referenceReynolds,maximumIterations,tolerance);
        const Real speedPlus = terminal.speedPlus;
        const Profile& accepted = terminal.layer;
        const Real residual = terminal.largestResidual();
        if (speedPlus <= Real(0) || !std::isfinite(residual)) return {};
        const Real uTau = in.slipSpeed/speedPlus;
        const Real density = wallDensity(in, accepted);
        const Real nu = in.viscosity/density;
        const Real conductivity = in.conductivity
            *(accepted.distancePlus/accepted.conductiveDistancePlus);
        const Real heatFlux = conductivity*in.inverseDistance*accepted.energyDrive;
        const Real dynamicViscosity = (density*uTau/speedPlus)/in.inverseDistance;
        const Real nut = ugkpwall::maximum(Real(0), (dynamicViscosity-in.viscosity)/in.referenceDensity);
        const Real yPlus = uTau/(in.inverseDistance*nu);
        const bool valid = std::isfinite(heatFlux) && std::isfinite(conductivity)
            && conductivity > Real(0) && std::isfinite(nut) && std::isfinite(yPlus)
            && std::isfinite(accepted.wallTemperature) && accepted.wallTemperature > Real(0);
        return {{uTau, yPlus, nut}, {conductivity, valid, heatFlux},
            accepted.wallTemperature, accepted.recoveryRise, residual};
    }
};

#undef UGKP_COMPRESSIBLE_WALL_HD
