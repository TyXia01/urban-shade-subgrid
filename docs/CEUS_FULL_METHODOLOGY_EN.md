# Materials and methods

## 1. Study design and scope

We developed a physically constrained downscaling framework for estimating directional direct-beam urban shading from coarse urban morphology data. The framework addresses a scale mismatch: building cover, building height, canopy cover, vegetation height, leaf area index (LAI), and terrain elevation are often available at several-hundred-metre resolution, whereas shading depends on subpixel three-dimensional structure, solar direction, and overlapping obstruction by buildings, vegetation, and terrain. The proposed method converts each 500 m cell into a deterministic 25 m horizontal proxy geometry using area-balanced Bayer ordered occupancy, voxelizes this geometry at a 5 m vertical resolution, traces direct solar rays through the three-dimensional scene, and aggregates the resulting transmittance and source attribution fields to a 100 m evaluation grid.

The evaluation was organized into four evidence levels. Analytical and software tests assessed numerical and physical closure. Controlled degradation experiments isolated errors attributable to subgrid representation. Public high-resolution city data were designated for model-reference validation. Finally, after parameter freezing, the method was applied to the complete urban boundaries of Amsterdam, Phoenix, Tokyo, and Rio de Janeiro. Complete-city maps demonstrate applicability, mechanistic attribution, and computational scalability; accuracy claims require comparison with an independent high-resolution reference.

The method reconstructs a proxy shading response consistent with coarse-cell statistics. It does not infer the true locations of individual streets, buildings, or trees.

## 2. Study cities and spatial domains

City boundaries were extracted from `GUB2018_3280.shp` using the `CityID3280` identifier. Four cities were selected to span contrasting urban morphology, vegetation, and terrain conditions: Amsterdam (CityID 1869), Phoenix (2557), Tokyo (1724), and Rio de Janeiro (981). Calculations were conducted in local projected coordinate reference systems: EPSG:28992, EPSG:32612, EPSG:32654, and EPSG:32723, respectively.

The full polygon of each city was included. The modelling extent was expanded by 1 km and aligned to the 500 m grid to retain potential shadows cast into the city from objects near its boundary. Final city-level statistics were restricted to 100 m cells intersecting the city polygon and were weighted by the fractional city area within each cell.

## 3. Coarse urban morphology data

Each 500 m cell \(q\) was described by six co-registered fields: built fraction \(f_b(q)\), representative building height \(H_b(q)\), canopy fraction \(f_v(q)\), representative vegetation height \(H_v(q)\), area-mean LAI \(L(q)\), and terrain elevation \(z_g(q)\). The current city configurations reference 2020 GHSL built surface, a 2020 500 m building-height raster, a 2019 30 m urban vegetation-height product, monthly and annual 2019 LAI products, and a 1 km DEM. Formal product names, versions, digital object identifiers, licences, and acquisition periods must be added to the manuscript data table after source verification.

ERA5 surface solar radiation and FDIR files are registered in the project configuration but are not used by the present three-dimensional shading calculation. The model estimates dimensionless directional direct-beam transmittance and does not currently scale it by observed or reanalysis irradiance.

All raster data were reprojected to the city-specific 500 m grid. Area-average resampling was used for built surface, building height, and LAI, whereas bilinear resampling was used for the DEM. The internal array convention increases from south to north along the first dimension and from west to east along the second dimension; north-up source rasters were vertically reversed after reprojection.

Canopy cover and conditional vegetation height were derived from the 30 m vegetation-height layer. Source cells higher than 1 m were classified as canopy. Canopy fraction was calculated as the proportion of canopy cells within each target cell, and vegetation height was calculated as the conditional mean over those cells. GHSL built surface area was divided by \(10,000\ {\rm m^2}\) and clipped to \([0,1]\). Building height, vegetation height, and LAI were restricted to 0-500 m, 0-60 m, and 0-10, respectively.

Missing monthly LAI was first filled with annual LAI. If vegetation height exceeded 3 m and LAI remained missing or below 0.1, LAI was set to 1.5. Missing terrain values were filled with the median terrain elevation within the city. Structural fields outside the city mask were set to zero, while outside-city terrain was assigned the same terrain fill value.

## 4. Fractional city weighting

The city boundary was rasterized independently at 25 m and aggregated to the 100 m evaluation grid. This produced a fractional city weight \(w_i\) for each evaluation cell. City-level means were calculated as

\[
\bar{x}_{city}=\frac{\sum_i w_i x_i}{\sum_i w_i}.
\]

This weighting was applied to component blocking, combined blocking, and Shapley source contributions.

## 5. Area-balanced Bayer subgrid parameterization

### 5.1 Building occupancy

Each 500 m cell was divided into \(20\times20\) horizontal subcells of 25 m, giving \(N=400\) candidate locations. The target number of building subcells was

\[
n_b={\rm round}(f_bN).
\]

A centred \(8\times8\) Bayer threshold matrix provided a deterministic ordering of the subcells. The Bayer pattern was repeated across the \(20\times20\) block, and repeated ranks were resolved using a fixed row-major tie breaker. The first \(n_b\) ranked subcells were marked as occupied. The reconstructed fraction therefore satisfied

\[
|\hat f_b-f_b|\leq \frac{0.5}{N}=0.00125.
\]

The Bayer representation was used to generate a reproducible and spatially distributed proxy geometry in the absence of subpixel layout information. It was not interpreted as a reconstruction of actual building locations. The primary building phase was fixed at \((0,0)\); all 64 translations of the \(8\times8\) matrix were evaluated in the phase-sensitivity analysis.

### 5.2 Vegetation occupancy and horizontal overlap

The requested number of canopy subcells was \(n_v={\rm round}(f_vN)\). Canopy was allocated only to subcells not occupied by buildings, using a Bayer phase of \((3,5)\). If the requested canopy area exceeded the available open area, occupancy was capped:

\[
\hat n_v=\min(n_v,N-n_b).
\]

This constraint prevented one horizontal location from simultaneously representing an opaque building and canopy. The frequency and magnitude of canopy capping should be reported as an input-consistency diagnostic.

## 6. Three-dimensional voxel scene

The horizontal proxy geometry was extruded on a 5 m vertical grid. Building columns contained

\[
N_b=\left\lceil H_b/\Delta z\right\rceil
\]

layers, with \(\Delta z=5\) m. Terrain elevation was expressed relative to the minimum elevation in the current scene and rounded to the vertical grid. Ray receivers were placed at the ground surface in open subcells and at roof level in building subcells. The estimated field therefore represents direct-beam exposure at ground or roof receiving surfaces rather than pedestrian-height thermal exposure.

Vegetation columns were created when vegetation height exceeded 1 m and canopy-local LAI was at least 0.1. Foliage was restricted to the upper 70% of each vegetation column. Vegetation optical depth was set to zero within terrain or building voxels, preserving explicit separation among terrain, opaque construction, and foliage.

## 7. Semi-transparent vegetation optics

Input LAI was interpreted as an average over the complete coarse-cell area. Canopy-local LAI was therefore

\[
L_c=\frac{L}{f_v},\qquad f_v>0.
\]

For a discretized crown depth \(D_c\), leaf area density was

\[
{\rm LAD}=\frac{L_c}{D_c}.
\]

The reference optical depth of a vertical vegetation voxel was

\[
\tau_k=k_e\Omega\,{\rm LAD}\,\Delta z,
\]

where the extinction coefficient was \(k_e=0.5\) and the clumping index was \(\Omega=0.9\). For a ray segment of length \(\ell_k\), path optical depth was

\[
\tau_{{path},k}=\tau_k\frac{\ell_k}{\Delta z}.
\]

Vegetation transmittance followed the Beer-Lambert relation:

\[
T_v=\exp\left(-\sum_k\tau_{{path},k}\right).
\]

This continuous optical representation retained dependence on LAI, crown depth, and solar elevation, unlike an opaque-canopy approximation.

## 8. Directional three-dimensional ray tracing

Solar azimuth was measured clockwise from north, and solar elevation was measured above the horizontal plane. For azimuth \(a\) and elevation \(e\), the ray direction was

\[
d_x=\cos(e)\sin(a),\quad
d_y=\cos(e)\cos(a),\quad
d_z=\sin(e).
\]

One ray was initiated from the centre of each 25 m receiving subcell and marched towards the sun using the Amanatides-Woo three-dimensional digital differential analyser. The traversal recorded whether the ray intersected an opaque building, whether it intersected terrain, and the path length through every vegetation voxel.

Ray traversal continued after a building or terrain intersection so that vegetation optical depth behind an opaque obstruction remained available for overlap attribution. Building and terrain transmittances were binary:

\[
T_b=
\begin{cases}
0,&\text{building intersection},\\
1,&\text{otherwise},
\end{cases}
\qquad
T_g=
\begin{cases}
0,&\text{terrain intersection},\\
1,&\text{otherwise}.
\end{cases}
\]

Combined direct-beam transmittance and blocking were

\[
T=T_bT_vT_g,\qquad S=1-T.
\]

The GPU implementation used a CuPy raw CUDA kernel. Solar directions were processed sequentially: each direction was traced, aggregated to 100 m, and transferred to host memory before the next direction was evaluated. This streaming design bounded GPU memory during whole-city calculations.

The complete-city application used nine standardized directions: azimuths of 90°, 180°, and 270° crossed with elevations of 20°, 35°, and 50°. The azimuth sectors were labelled morning, midday, and evening for visualization, but they represent standardized eastern, southern, and western directions rather than local clock time. The full controlled benchmark used eight 45° azimuth sectors and elevations of 10°, 20°, 35°, and 50°, giving 32 directions.

## 9. Overlap closure and Shapley attribution

Marginal building, vegetation, and terrain blocking were

\[
B=1-T_b,\quad V=1-T_v,\quad G=1-T_g.
\]

Their exact union followed inclusion-exclusion:

\[
S=B+V+G-BV-BG-VG+BVG.
\]

To obtain additive source contributions without double counting, pairwise and triple overlaps were allocated according to the three-player Shapley solution:

\[
\phi_b=B-\frac{1}{2}BV-\frac{1}{2}BG+\frac{1}{3}BVG,
\]

\[
\phi_v=V-\frac{1}{2}BV-\frac{1}{2}VG+\frac{1}{3}BVG,
\]

\[
\phi_g=G-\frac{1}{2}BG-\frac{1}{2}VG+\frac{1}{3}BVG.
\]

The contributions closed exactly to total blocking:

\[
\phi_b+\phi_v+\phi_g=S.
\]

Bayer ordered occupancy and Shapley attribution serve different purposes: Bayer occupancy parameterizes proxy geometry, whereas Shapley attribution partitions overlapping blocking. No Bayesian inference or "Bayesian dithering" was used.

## 10. Aggregation to the evaluation grid

All physical combinations were completed at 25 m before aggregation. For a 100 m cell containing \(4\times4\) subcells,

\[
\bar T=\frac{1}{16}\sum_{j=1}^{16}
T_{b,j}T_{v,j}T_{g,j}.
\]

The combined field was aggregated directly rather than reconstructed by multiplying separately averaged component transmittances because

\[
\overline{T_bT_vT_g}\neq
\overline{T_b}\,\overline{T_v}\,\overline{T_g}
\]

in the presence of spatial covariance and overlap. The difference between these formulations was tested in the post-aggregation independence ablation.

## 11. Haloed whole-city computation

The 500 m scene was partitioned into core blocks of at most \(20\times20\) coarse cells, corresponding to 10 km by 10 km. Each core block was surrounded by a shadow halo. After tracing, only the core result was retained and mosaicked into the complete 100 m city field.

Halo distance was estimated conservatively from terrain relief, maximum object height, and the minimum solar elevation:

\[
D_h=\frac{\Delta z_{terrain}+\max(H_b,H_v)}
{\tan(e_{min})},
\]

\[
n_h=\max\left(2,
\left\lceil\frac{D_h}{500\ {\rm m}}\right\rceil+1\right).
\]

The resulting halos were 2 coarse cells for Amsterdam, 6 for Phoenix, and 3 for both Tokyo and Rio de Janeiro.

## 12. Validation framework

### 12.1 Analytical and software verification

Verification cases tested an unobstructed scene, Beer-Lambert attenuation through a prescribed vegetation layer, vegetation accumulation behind a building hit, separation of terrain and building intersections, inclusion-exclusion closure, Shapley closure, Bayer area error, Bayer reproducibility and phase sensitivity, mean-conserving aggregation, conservative non-integer scale transfer, weighted real-tile statistics, and rejection of invalid grid combinations. The project currently collects 27 automated tests: 26 pass in the base environment, while one optional Rasterio reprojection test is skipped there and was separately verified in the Rasterio-enabled `cupy_env`. A dependency-free notebook check can also be run without `pytest`.

### 12.2 Controlled degradation benchmark

Explicit high-resolution synthetic scenes were generated at 10 m horizontal and 5 m vertical resolution. Rectangular buildings, circular canopy patches, and gentle terrain slopes represented four morphology classes: high-rise, compact, green, and arid. Direct ray tracing of the fine scene, aggregated to 100 m, provided the reference. The same scene was then aggregated to 500 m built fraction, conditional building height, canopy fraction, conditional vegetation height, area-mean LAI, and terrain elevation. Each downscaling method reconstructed a 25 m proxy scene from these coarse statistics.

The paper-level benchmark used 2 km by 2 km scenes, 32 solar directions, and random seed 20260607. Because fine reference and coarse input originated from the same scene, this experiment isolated subgrid parameterization error from product, acquisition-date, and registration errors.

### 12.3 Public high-resolution model-reference validation

Two complementary validation chains were specified. In controlled real-city degradation, open LiDAR, DSM/DTM, and three-dimensional building data are used to construct a 5 m or finer model reference. Coarse 500 m inputs are then aggregated from the same reference. In operational validation, the present global coarse products are retained while the high-resolution model reference is derived independently from local data. The latter therefore includes product, temporal, registration, and downscaling errors.

Feasible reference sources include AHN high-resolution elevation grids and point clouds together with 3DBAG for Amsterdam; USGS 3DEP lidar point clouds and elevation products for Phoenix; and MLIT Project PLATEAU CityGML building models for Tokyo. The DATA.Rio/Instituto Pereira Passos portal must be audited for a temporally appropriate, city-wide DSM/DTM and building dataset before Rio de Janeiro can be treated as a reference-validation city. If equivalent data cannot be obtained, Rio should remain a parameter-frozen application city without an accuracy claim.

The official source-verification entry points are the [AHN Viewer](https://www.ahn.nl/ahn-viewer), [3DBAG documentation](https://docs.3dbag.nl/en/), [USGS 3DEP products and services](https://www.usgs.gov/3d-elevation-program/about-3dep-products-services), [USGS 3DEP Lidar Explorer](https://apps.nationalmap.gov/lidar-explorer/), [MLIT Project PLATEAU Open Data](https://www.mlit.go.jp/plateau/open-data/), and the [DATA.Rio portal](https://www.data.rio/).

High-resolution numerical shadow fields should be described as model references rather than absolute ground truth because they retain assumptions concerning geometric simplification, LAI, and extinction. Where orthophotos with documented acquisition time and solar geometry are available, observed shadow masks may provide an additional independent check.

### 12.4 Validation sampling and harmonization

For each city with an eligible reference, twelve 1 km by 1 km core tiles should be selected before inspecting model errors: three high-density or high-rise tiles, three compact low- to mid-rise tiles, three open low-density tiles, and three canopy-rich mixed tiles. Morphology strata should be defined using reference building cover, building-height quantiles, canopy cover, and terrain slope. A context buffer based on the same halo equation should surround every core tile, while evaluation should be restricted to the 1 km core.

All reference and coarse data should be transformed to a common horizontal and vertical datum. Acquisition years, point density or level of detail, and data gaps should be recorded. Tiles affected by major building change, land-cover change, or incomplete lidar strips should be masked. The primary analysis should preferably use source-date differences no greater than three years, with larger mismatches examined separately.

## 13. Baselines and ablations

The occupancy comparison included four methods. Balanced Bayer assigned exactly \({\rm round}(fN)\) occupied subcells. Hard threshold classified the complete coarse cell as occupied when \(f\geq0.5\). Bernoulli occupancy sampled each subcell independently with probability \(f\); 50 realizations were averaged in the paper-level experiment. The continuous-fraction baseline generated no horizontal geometry and used

\[
T_b=(1-f_b)^{1/\sin e},
\qquad
T_v=\exp[-k_e\Omega L/\sin e].
\]

Because the continuous baseline has no horizontal structure, it cannot respond to solar azimuth. Bayer-setting sensitivity was separated into three interpretable experiments. First, common-translation sensitivity moved the building phase through all \(8\times8=64\) origins while preserving the default vegetation offset of \((3,5)\), thereby isolating translation relative to the coarse-grid origin. Second, relative-phase sensitivity fixed the building phase at \((0,0)\) and moved the vegetation phase through all 64 positions, thereby testing the relative building-canopy ordering under horizontal exclusion. Third, horizontal discretization sensitivity used subcell resolutions of 10, 20, 25, and 50 m with fixed phases, and aggregated every estimate to the common 100 m evaluation grid.

All three experiments used the same controlled compact-city scene, random seed, and nine standardized solar directions. Each setting was evaluated with direction-averaged RMSE, MAE, bias, correlation, Wasserstein distance, and FSS. The two phase experiments additionally reported the mean, standard deviation, minimum, and maximum across their 64 settings.

A focused multi-scale comparison was added at nominal horizontal resolutions of 1, 5, 10, and 30 m to examine the relationship between geometric refinement and the evaluation scale. It used four controlled 1 km by 1 km scenes representing high-rise, compact, green, and arid morphologies, together with a 5 m explicit reference, 500 m coarse inputs, and a common 100 m evaluation grid. The 1, 5, and 10 m settings used \(500\times500\), \(100\times100\), and \(50\times50\) subcells per coarse cell. Because 30 m does not divide 500 m, the nominal 30 m setting used \(17\times17\) subcells, corresponding to an effective resolution of

\[
\Delta x_{30}=\frac{500}{17}=29.41\ {\rm m}.
\]

Native ray-tracing fields were conservatively transferred to 100 m using the true overlap area \(A_{ij}\) between source subcell \(i\) and target cell \(j\):

\[
\bar S_j=\frac{\sum_i A_{ij}S_i}{\sum_i A_{ij}}.
\]

This preserves constant fields and the domain-wide area mean without rounding or cropping the 29.41 m grid. The comparison reported morphology-specific and cross-morphology error means and standard deviations, native receiver count, voxel memory, and runtime for nine directions. It was interpreted as a scale-matching and computational-cost experiment; the lowest error in controlled synthetic scenes does not establish a universally optimal resolution for real cities.

The multi-scale maps were additionally applied to real inputs from Amsterdam, Phoenix, Tokyo, and Rio de Janeiro. A fixed `dense` rule selected one 1 km by 1 km tile from each complete 500 m city scene. Candidate windows were required to contain at least 75% valid city area, and were ranked using building fraction and relative building height,

\[
Q=f_b\left(1+\frac{h_b}{P_{90}(h_b)}\right).
\]

Because selection did not use any shading output, the mapped tiles were not chosen post hoc for favourable scale behaviour. Each central tile was expanded by one 500 m coarse cell on every available side for voxelization and ray tracing, normally producing a 2 km by 2 km computational context. Only the central 1 km was retained for statistics and mapping. The 1, 5, 10, and nominal 30 m settings therefore used identical locations, context, Bayer phases, nine solar directions, and 100 m evaluation cells. Real-city outputs included area-weighted blocking means, spatial standard deviations, runtime, voxel memory, and pairwise MAE, RMSE, bias, correlation, Wasserstein distance, and quantile differences.

These real-city comparisons quantify scale consistency under observed coarse inputs; they are not accuracy validation. Accuracy claims require an independent high-resolution building, canopy, and terrain reference for the same tiles.

Vegetation and overlap ablations comprised the full model, no vegetation, opaque vegetation, homogeneous vegetation, independent multiplication after aggregation, and additive blocking without overlap correction. These variants tested the need for semi-transparent three-dimensional vegetation, horizontal building-canopy exclusion, joint calculation before aggregation, and explicit overlap correction.

## 14. Accuracy and spatial skill metrics

For reference blocking \(y_i\) and estimated blocking \(\hat y_i\), the primary metrics were mean absolute error,

\[
{\rm MAE}=\frac{1}{n}\sum_i|\hat y_i-y_i|,
\]

root mean square error,

\[
{\rm RMSE}=
\sqrt{\frac{1}{n}\sum_i(\hat y_i-y_i)^2},
\]

and bias,

\[
{\rm Bias}=\frac{1}{n}\sum_i(\hat y_i-y_i).
\]

Pearson correlation, Wasserstein distance, and errors in the 5th, 50th, and 95th percentiles were also reported. Spatial skill was assessed with the Fractions Skill Score (FSS) for blocking above 0.5 at 100 m and 300 m neighbourhoods:

\[
{\rm FSS}=1-
\frac{\overline{(p_{\hat y}-p_y)^2}}
{\overline{p_{\hat y}^{\,2}+p_y^{\,2}}}.
\]

Sensitivity analyses should repeat the FSS calculation at thresholds of 0.25 and 0.75. Computational performance should include preprocessing, tracing and mosaicking, total runtime, peak GPU memory, and runtime per million 25 m receivers per solar direction.

## 15. Statistical analysis

The independent unit was the 1 km reference tile rather than the individual 100 m cell. Methods were compared using paired errors from the same tile and solar direction. The primary mixed-effects model for RMSE included method, solar elevation, morphology class, method-by-elevation and method-by-morphology interactions, a fixed city effect, and a random intercept for tile nested within city:

\[
\begin{aligned}
{\rm RMSE}_{ijks}=
&\beta_0+\beta_1{\rm Method}_i+
\beta_2{\rm Elevation}_j+
\beta_3{\rm Morphology}_k\\
&+\beta_4({\rm Method}\times{\rm Elevation})_{ij}
+\beta_5({\rm Method}\times{\rm Morphology})_{ik}\\
&+\alpha_{\rm city}+u_{\rm tile}+\epsilon_{ijks}.
\end{aligned}
\]

City was treated as a fixed effect because the number of cities was small. Confidence intervals should be obtained using 2,000 tile-cluster bootstrap replicates; resampling individual 100 m cells would underestimate spatial dependence. Pairwise method contrasts should report absolute differences, 95% confidence intervals, standardized effect sizes, and Holm-adjusted \(P\) values. Transferability should be assessed using leave-one-city-out validation or a parameter-frozen external city.

## 16. Whole-city attribution and visualization

For the city application, Shapley contributions were averaged over elevations of 20°, 35°, and 50° within each eastern, southern, or western azimuth sector:

\[
\bar\phi_{c,p}=
\frac{1}{3}\sum_{e\in\{20^\circ,35^\circ,50^\circ\}}
\phi_{c,p,e}.
\]

One static Sankey diagram was produced for each city. Left-side nodes represented the three standardized azimuth sectors, right-side nodes represented building, vegetation, and terrain, and link width represented the city-area-weighted mean Shapley contribution. The diagrams show changes in source composition across discrete solar sectors and should not be interpreted as continuous diurnal time series.

Each city was represented by four blocking maps: one mean over all nine standardized directions and three sector-specific means for morning, midday, and evening, each averaged over elevations of 20°, 35°, and 50°. All maps were reprojected to WGS 84 (EPSG:4326), displayed longitude and latitude axes, and used a common 0-1 colour scale. Scale-bar length was calculated geodesically on the WGS 84 ellipsoid rather than from an uncorrected degree-to-distance conversion. Each map also included the complete city boundary, continuous legend, north arrow, CRS, and a note that the source evaluation grid was 100 m. Manuscript figures were exported as PNG files.

## 17. Reproducibility and limitations

The workflow was implemented in Python using GeoPandas, Rasterio, and PyProj for geospatial preparation; NumPy, SciPy, and Pandas for numerical processing; and CuPy for GPU ray tracing. The Jupyter workflow exports directional metrics, compressed 100 m fields, static Sankey diagrams, Bayer-setting sensitivity tables and figures, real-city 1/5/10/30 m Bayer maps, and morning, midday, evening, and nine-direction-mean WGS 84 city maps. Fixed Bayer phases, explicit random seeds, city identifiers, tile-selection rules, computational and output coordinate systems, grid dimensions, halo sizes, and runtimes are retained in the outputs.

The method has five principal boundaries. First, Bayer occupancy represents proxy geometry and does not recover actual object locations. Second, the present model treats directional direct radiation only and excludes diffuse sky radiation, clouds, reflection, and multiple scattering. Third, the receiving surface is ground or roof rather than pedestrian height. Fourth, fixed vegetation optical parameters introduce uncertainty and require sensitivity analysis. Fifth, complete-city applications do not replace high-resolution reference validation. Until the public-data validation is completed, the four-city results support computational feasibility and mechanistic comparison, but not a definitive empirical accuracy claim.

## Items requiring completion before submission

1. Verify the formal versions, licences, and citations of all global input products.
2. Record the acquisition year, point density or level of detail, vertical datum, and coverage of every high-resolution reference.
3. Release the reference preprocessing workflow and tile manifest.
4. Insert the measured validation statistics and uncertainty intervals.
5. Complete sensitivity analyses for extinction coefficient, clumping index, and crown fraction.
6. Retain an explicit statement that morning, midday, and evening denote standardized azimuth sectors rather than local clock time.
7. Add formal citations for Bayer ordered dithering, 3D-DDA traversal, Beer-Lambert attenuation, Shapley values, FSS, and all input data products.
