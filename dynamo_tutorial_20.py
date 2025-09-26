import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", message="numpy.dtype size changed")

import dynamo as dyn

dyn.configuration.set_figure_params('dynamo', background='white')
# dyn.pl.style(font_path='Arial')
dyn.get_all_dependencies_version()

# %%
adata_hsc_raw = dyn.sample_data.hematopoiesis_raw()
adata_hsc_raw

# %%
selected_genes_to_use = adata_hsc_raw.uns["genes_to_use"]

# %%
preprocessor = dyn.pp.Preprocessor(force_gene_list=selected_genes_to_use)
preprocessor.config_monocle_recipe(adata_hsc_raw, n_top_genes=len(selected_genes_to_use))                               
preprocessor.preprocess_adata_monocle(
    adata_hsc_raw,
    tkey="time",
    experiment_type="one-shot",
)

# %%
adata_hsc_raw.var.use_for_pca.sum()

# %%
dyn.tl.reduceDimension(adata_hsc_raw, n_pca_components=20)

# %%
dyn.tl.moments(adata_hsc_raw, group="time")

# %%
adata_hsc_raw.uns["pp"]["has_splicing"] = False
dyn.tl.dynamics(adata_hsc_raw, group="time",
                one_shot_method="sci_fate", model="deterministic");

# %%
adata_hsc_raw.obs.time.unique()

# %%
adata_hsc_raw

# %%
# Usage
dyn.tl.calculate_velocity_alpha_minus_gamma_s(adata_hsc_raw)

# %%
dyn.tl.cell_velocities(
    adata_hsc_raw,
    enforce=True,
    X=adata_hsc_raw.layers["M_t"],
    V=adata_hsc_raw.layers["velocity_alpha_minus_gamma_s"],
    method="cosine",
);

# %%
adata_hsc_raw.write_h5ad("dynamo_hematopoiesis_20_pcs.h5ad")
