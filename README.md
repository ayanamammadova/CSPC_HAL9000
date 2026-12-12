To execute the entire Snakemake workflow again from the beginning, open the terminal in the project root directory and run the following commands.

**1. Remove previously generated files:**

```bash
rm -rf data/processed/*
rm -rf results/tables/*
rm -rf results/figures/*
rm -f results/test_cleaning.done
```

**2. Perform a dry run to check the execution plan:**

```bash
snakemake -n --cores 1
```

**3. Execute the complete workflow:**

```bash
snakemake --cores 1
```
