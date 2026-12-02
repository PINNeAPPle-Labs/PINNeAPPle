"""Positional astronomy and astrophysics for the PINNeAPPle observatory.

An independent NumPy implementation, validated against USNO NOVAS, JPL Horizons and skyfield
(``tests/test_astro_accuracy.py``):

* :mod:`.timescales`  UTC / TAI / TT / TDB / UT1, sidereal time
* :mod:`.spk`         JPL SPK kernel reader (DE421 and later, public domain ephemerides)
* :mod:`.frames`      bias / precession (IAU 2006) / nutation, geodetic, horizon, ecliptic
* :mod:`.astrometry`  apparent places (light time, deflection, aberration), refraction, airmass, extinction
* :mod:`.phenomena`   rise / transit / set, twilight, phases, magnitudes, elongations, eclipses, transits
* :mod:`.satellites`  TLE + SGP4, look angles, visible passes and magnitudes
* :mod:`.stars`       Yale Bright Star Catalogue, stellar luminosity / temperature / radius, Planck spectra
* :mod:`.orbits`      Keplerian elements, propagation, light time and Doppler
* :mod:`.nbody`       symplectic and Runge-Kutta N-body integrators with conservation diagnostics
* :mod:`.surrogate`   physics-informed neural orbit surrogate with conformal bands and a trust verdict
* :mod:`.lensing`     black-hole lensing of the real sky, Einstein radius, shadow size vs the EHT
* :mod:`.eht_imaging` black-hole imaging as an inverse problem: the (u, v) coverage of the array, the crescent's
                     visibilities, the fit with and without a physics prior, and the measured prior dependence
* :mod:`.lens_model`  strong lensing as an inverse problem: an SIE + shear model, its images, and the physics
                     checks (positive convergence, the lens equation, multiplicity against the caustics)
* :mod:`.journey`     a trip to a target: heliocentric / galactic positions, distance, light time, magnitude vs distance
* :mod:`.observing`   observing sessions: visibility, air mass, extinction, sky brightness, optics, slews, field rotation
* :mod:`.facts`       info cards in English and Portuguese: numbers with sources, curiosities, history, quiz
* :mod:`.galactic`    orbits in a galactic mass model and its rotation curve, through galpy (optional)

    from pinneapple_physics.astro import Observer, Time, apparent
    p = apparent("jupiter", Time.now(), Observer(-23.55, -46.63, 760))

    from pinneapple_physics.astro import galactic
    path = galactic.integrate_orbit(t_end=1.0)      # needs galpy: pip install "pinneapple[astro]"
"""
from . import galactic
from .astrometry import (
                        Apparent,
                        Observer,
                        UnknownTarget,
                        airmass,
                        apparent,
                        extinction_mag,
                        refraction_deg,
                        resolve_target,
                        star_apparent,
)
from .ephemeris import AU_KM, BODIES, PLANETS, Ephemeris, default_ephemeris
from .frames import angular_separation, position_angle
from .nbody import compare_integrators
from .phenomena import (
                        body_summary,
                        events,
                        lunar_eclipses,
                        lunar_phase_events,
                        magnitude,
                        moon_phase,
                        observing_window,
                        planet_events,
                        planetary_transits,
                        rise_transit_set,
                        seasons,
                        sky_state,
                        solar_eclipses,
                        twilight_events,
)
from .timescales import Time, gast_hours

__all__ = ["galactic", "Apparent", "Observer", "UnknownTarget", "airmass", "apparent", "extinction_mag",
           "refraction_deg", "resolve_target", "star_apparent",
           "AU_KM", "BODIES", "PLANETS", "Ephemeris", "default_ephemeris", "angular_separation", "position_angle",
           "compare_integrators",
           "body_summary", "events", "lunar_eclipses", "lunar_phase_events", "magnitude", "moon_phase",
           "observing_window", "planet_events", "planetary_transits", "rise_transit_set", "seasons", "sky_state",
           "solar_eclipses", "twilight_events", "Time", "gast_hours"]
