// Tabular Editor 2 C# Automation Script 01: Apply VertiPaq & Star-Schema BPA Best Practices
// Run via: TabularEditor.exe <model.bim> -S bi/scripts/01_apply_bpa_fixes.csx -TMDL bi/omnimarket.SemanticModel/definition

// 1. Hide all many-side foreign key columns in relationships & disable implicit summarization
foreach (var rel in Model.Relationships)
{
    if (rel.FromColumn != null)
    {
        rel.FromColumn.IsHidden = true;
        rel.FromColumn.SummarizeBy = AggregateFunction.None;
    }
}

// 2. Ensure ALL *_id columns across dimensions and facts never auto-summarize
foreach (var t in Model.Tables)
{
    foreach (var c in t.Columns)
    {
        if (c.Name.EndsWith("_id"))
        {
            c.SummarizeBy = AggregateFunction.None;
        }
        // VertiPaq RAM optimization: disable MDX attribute hierarchies on hidden numeric fact columns
        if (t.Name.StartsWith("fct_") && c.IsHidden && c.DataType != DataType.String)
        {
            c.IsAvailableInMDX = false;
        }
    }
}

// 3. Hide internal RLS security bridge table from report field list
if (Model.Tables.Contains("dim_rls_city_access"))
{
    Model.Tables["dim_rls_city_access"].IsHidden = true;
}

// 4. Disable implicit measures so Calculation Groups work safely across the entire model
Model.DiscourageImplicitMeasures = true;
