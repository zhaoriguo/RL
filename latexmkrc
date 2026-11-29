add_cus_dep('tex', 'aux', 0, 'makeexternaldocument');
sub makeexternaldocument {
    my ($other) = @_;
    return 0 if $root_filename eq $other;
    return system('latexmk', '-norc', '-cd', '-pdf', "$other.tex");
}
