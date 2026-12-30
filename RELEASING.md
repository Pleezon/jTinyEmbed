# Releasing to Maven Central

## Once

1. Sign in to [central.sonatype.com](https://central.sonatype.com) with the GitHub account `Pleezon` and check that
   the namespace `io.github.pleezon` is verified.
2. Create a signing key and publish its public half. Back up the key and its passphrase.

   ```sh
   gpg --full-generate-key
   gpg --list-secret-keys --keyid-format long
   gpg --keyserver keyserver.ubuntu.com --send-keys KEY_ID
   ```

   The name and email address of the key become public.
3. Generate a user token on central.sonatype.com and put it in `~/.m2/settings.xml`, never in this repository:

   ```xml
   <settings>
     <servers>
       <server>
         <id>central</id>
         <username>TOKEN_USERNAME</username>
         <password>TOKEN_PASSWORD</password>
       </server>
     </servers>
   </settings>
   ```

## Every release

1. Set the version, also in the README. Published versions can never be changed or deleted.

   ```sh
   mvn versions:set -DnewVersion=0.1.1 -DprocessAllModules -DgenerateBackupPoms=false
   ```
2. Check that CI passes, including Java 8.
3. Optional: build and sign everything without uploading.

   ```sh
   mvn -Prelease -DskipUpload clean deploy
   ```
4. Upload. This only validates; nothing is public yet.

   ```sh
   mvn -Prelease clean deploy
   ```
5. Check the deployment on [central.sonatype.com](https://central.sonatype.com/publishing/deployments) and press
   Publish.
6. Tag the release: `git tag v0.1.1 && git push --tags`
