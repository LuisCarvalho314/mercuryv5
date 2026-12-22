import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import net.automatalib.alphabet.Alphabet;
import net.automatalib.alphabet.impl.Alphabets;
import net.automatalib.automaton.transducer.impl.CompactMoore;
import net.automatalib.util.automaton.Automata;
import net.automatalib.util.automaton.minimizer.HopcroftMinimizer;
import net.automatalib.util.partitionrefinement.PruningMode;
import net.automatalib.word.Word;

/** Oracle-only analysis of a complete physical-state Moore machine. */
public final class MooreAudit {
    private static final int ACTIONS = 4;

    private MooreAudit() {}

    private static String trace(CompactMoore<Integer, String> machine, int start, Word<Integer> word) {
        StringBuilder result = new StringBuilder(machine.getStateProperty(start));
        int state = start;
        for (Integer action : word) {
            state = machine.getSuccessor(state, action);
            result.append(';').append(machine.getStateProperty(state));
        }
        return result.toString();
    }

    private static String actions(Word<Integer> word) {
        StringBuilder result = new StringBuilder();
        for (Integer action : word) {
            if (result.length() > 0) result.append(',');
            result.append(action);
        }
        return result.toString();
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Usage: MooreAudit machine.tsv");
        List<String> rows = Files.readAllLines(Path.of(args[0]));
        if (rows.isEmpty()) throw new IllegalArgumentException("Empty machine file");
        String[] header = rows.get(0).split("\\t", -1);
        if (header.length != 2 || !header[0].equals("N")) throw new IllegalArgumentException("Invalid header");
        int count = Integer.parseInt(header[1]);
        if (count < 1) throw new IllegalArgumentException("No states");
        Alphabet<Integer> alphabet = Alphabets.integers(0, ACTIONS - 1);
        CompactMoore<Integer, String> machine = new CompactMoore<>(alphabet);
        String[] outputs = new String[count];
        int[][] successors = new int[count][ACTIONS];
        for (int[] row : successors) Arrays.fill(row, -1);
        for (String row : rows.subList(1, rows.size())) {
            String[] parts = row.split("\\t", -1);
            if (parts[0].equals("S") && parts.length == 3) {
                int state = Integer.parseInt(parts[1]);
                if (state < 0 || state >= count || outputs[state] != null || parts[2].isEmpty())
                    throw new IllegalArgumentException("Invalid state row: " + row);
                outputs[state] = parts[2];
            } else if (parts[0].equals("T") && parts.length == 4) {
                int state = Integer.parseInt(parts[1]);
                int action = Integer.parseInt(parts[2]);
                int target = Integer.parseInt(parts[3]);
                if (state < 0 || state >= count || action < 0 || action >= ACTIONS ||
                    target < 0 || target >= count || successors[state][action] != -1)
                    throw new IllegalArgumentException("Invalid transition row: " + row);
                successors[state][action] = target;
            } else {
                throw new IllegalArgumentException("Invalid row: " + row);
            }
        }
        for (int state = 0; state < count; state++) {
            if (outputs[state] == null) throw new IllegalArgumentException("Missing output for state " + state);
            for (int action = 0; action < ACTIONS; action++)
                if (successors[state][action] < 0)
                    throw new IllegalArgumentException("Missing transition for " + state + "," + action);
            if (machine.addState(outputs[state]) != state)
                throw new IllegalStateException("Unexpected CompactMoore state numbering");
        }
        machine.setInitialState(0);
        for (int state = 0; state < count; state++)
            for (int action = 0; action < ACTIONS; action++)
                machine.setTransition(state, action, successors[state][action], null);

        int minimized = HopcroftMinimizer.minimizeUniversal(machine, alphabet, PruningMode.DONT_PRUNE).size();
        List<List<Integer>> classes = new ArrayList<>();
        List<String> witnesses = new ArrayList<>();
        for (int left = 0; left < count; left++) {
            for (int right = left + 1; right < count; right++) {
                Word<Integer> word = Automata.findSeparatingWord(machine, left, right, alphabet);
                if (word != null && outputs[left].equals(outputs[right])) {
                    String leftTrace = trace(machine, left, word);
                    String rightTrace = trace(machine, right, word);
                    if (leftTrace.equals(rightTrace))
                        throw new IllegalStateException("Separating word does not separate " + left + "," + right);
                    witnesses.add("W\t" + left + "\t" + right + "\t" + actions(word) +
                                  "\t" + leftTrace + "\t" + rightTrace);
                }
            }
            boolean assigned = false;
            for (List<Integer> block : classes) {
                if (Automata.findSeparatingWord(machine, block.get(0), left, alphabet) == null) {
                    block.add(left);
                    assigned = true;
                    break;
                }
            }
            if (!assigned) {
                List<Integer> block = new ArrayList<>();
                block.add(left);
                classes.add(block);
            }
        }
        if (classes.size() != minimized)
            throw new IllegalStateException("Pairwise equivalence disagrees with Hopcroft minimization");
        // AutomataLib's global construction (CharacterizingSets via Automata).
        List<Word<Integer>> characterizingSet = Automata.characterizingSet(machine, alphabet);
        System.out.println("P\t" + count + "\t" + minimized);
        for (List<Integer> block : classes) {
            StringBuilder ids = new StringBuilder();
            for (int state : block) {
                if (ids.length() > 0) ids.append(',');
                ids.append(state);
            }
            System.out.println("B\t" + ids);
        }
        for (String witness : witnesses) System.out.println(witness);
        for (int index = 0; index < characterizingSet.size(); index++)
            System.out.println("C\t" + index + "\t" + actions(characterizingSet.get(index)));
    }
}
