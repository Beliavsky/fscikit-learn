program test_spectral_function
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 implicit none
 type(spectral_embedding)::model
 type(csr_matrix)::sparse,duplicates
 real(dp)::a(3,3),lap(3,3),original(3,3),identity(2,2),degree(3)
 real(dp),allocatable::z(:,:),w(:,:),scaled(:,:),stored(:,:)
 integer::j
 a=0;a(1,2)=1;a(2,1)=1;a(2,3)=1;a(3,2)=1;original=a
 lap=-a;lap(1,1)=1;lap(2,2)=2;lap(3,3)=1
 z=spectral_embedding(a,n_components=2,norm_laplacian=.false.,drop_first=.true.)
 call require(all(shape(z)==[3,2]),'unnormalized spectral embedding shape')
 call require(maxval(abs(matmul(lap,z(:,1))-z(:,1)))<1.e-12_dp,'unnormalized first nontrivial eigenpair')
 call require(maxval(abs(matmul(lap,z(:,2))-3*z(:,2)))<1.e-12_dp,'unnormalized second nontrivial eigenpair')
 identity=0;identity(1,1)=1;identity(2,2)=1
 call require(maxval(abs(matmul(transpose(z),z)-identity))<1.e-12_dp,'unnormalized orthonormal embedding')
 w=spectral_embedding(a,2,.false.,.false.)
 call require(maxval(abs(matmul(lap,w(:,1))))<1.e-12_dp,'drop_first false retains constant eigenvector')
 scaled=spectral_embedding(7*a,2,.false.,.true.)
 call require(maxval(abs(abs(scaled)-abs(z)))<1.e-12_dp,'unnormalized embedding invariant under positive graph scaling')
 sparse=csr_from_dense(a);z=spectral_embedding(sparse,1,.true.,.true.);w=spectral_embedding(a,1)
 call require(maxval(abs(z-w))<1.e-12_dp,'dense and CSR normalized spectral functions')
 degree=[1._dp,2._dp,1._dp]
 call require(abs(sum(w(:,1)**2*degree)-1)<1.e-12_dp,'normalized embedding uses degree-weighted norm')
 duplicates=csr_from_arrays(3,3,[1,3,6,8],[2,2,1,3,3,2,2],[.4_dp,.6_dp,1._dp,.4_dp,.6_dp,.3_dp,.7_dp])
 stored=spectral_embedding(duplicates,1)
 call require(maxval(abs(stored-w))<1.e-12_dp,'spectral function aggregates CSR duplicate edges')
 model=spectral_embedding();model%affinity='precomputed';model%n_components=1;call model%fit(a)
 call require(maxval(abs(model%embedding_-w))<1.e-12_dp,'existing spectral estimator retains normalized behavior')
 z=spectral_embedding(a)
 call require(all(shape(z)==[3,2]),'functional default dimension retains dense full-spectrum behavior')
 call require(all(a==original),'spectral functions preserve input adjacency')
 print *,'spectral embedding functional tests passed'
end program
