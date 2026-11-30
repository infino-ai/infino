// Prints the tokens Lucene's PatternTokenizer, optionally followed by
// LowerCaseFilter, makes of every corpus input under every config. The
// output is the expected side of the pattern analyzer's oracle test.
//
// Run with Java 21+ and the lucene-core and lucene-analysis-common jars:
//   java -cp lucene-core.jar:lucene-analysis-common.jar \
//     LucenePatternOracle.java configs.txt corpus.txt > lucene_tokens.tsv
//
// Input lines are UTF-8 hex. Each output line is
//   <config id> TAB <input hex> TAB <token>...
// with each token written as <utf-8 hex>/<position increment>, or a single
// "!" field when Lucene threw.

import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HexFormat;
import java.util.List;
import java.util.regex.Pattern;
import org.apache.lucene.analysis.LowerCaseFilter;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.pattern.PatternTokenizer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.analysis.tokenattributes.PositionIncrementAttribute;

public class LucenePatternOracle {
  public static void main(String[] args) throws Exception {
    HexFormat hex = HexFormat.of();
    List<String> configs = Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8);
    List<String> inputs = Files.readAllLines(Path.of(args[1]), StandardCharsets.US_ASCII);
    StringBuilder out = new StringBuilder();
    for (String config : configs) {
      if (config.isBlank()) continue;
      String[] f = config.split("\t", 4);
      String id = f[0];
      boolean lowercase = Boolean.parseBoolean(f[1]);
      int group = Integer.parseInt(f[2]);
      Pattern pattern = Pattern.compile(f[3]);
      for (String inputHex : inputs) {
        String text = new String(hex.parseHex(inputHex), StandardCharsets.UTF_8);
        out.append(id).append('\t').append(inputHex).append('\t');
        try {
          Tokenizer tokenizer = new PatternTokenizer(pattern, group);
          tokenizer.setReader(new StringReader(text));
          TokenStream stream = lowercase ? new LowerCaseFilter(tokenizer) : tokenizer;
          CharTermAttribute term = stream.addAttribute(CharTermAttribute.class);
          PositionIncrementAttribute inc = stream.addAttribute(PositionIncrementAttribute.class);
          stream.reset();
          StringBuilder tokens = new StringBuilder();
          while (stream.incrementToken()) {
            if (tokens.length() > 0) tokens.append(' ');
            tokens.append(hex.formatHex(term.toString().getBytes(StandardCharsets.UTF_8)));
            tokens.append('/').append(inc.getPositionIncrement());
          }
          stream.end();
          stream.close();
          out.append(tokens);
        } catch (RuntimeException e) {
          out.append('!');
        }
        out.append('\n');
      }
    }
    System.out.print(out);
  }
}
