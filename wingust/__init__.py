"""wingust: dynamic gust response of a flexible tapered cantilever wing.

fem    : cubic Hermite finite elements, M, C, K, F (Lectures 18-19)
march  : trapezoid time marcher (Lectures 10-13)
gust   : FAA 1 - cos discrete gust (14 CFR 25.341)
loads  : root bending moment recovery and the quasi-static reference
params : baseline wing and flight condition
"""
