program test_tsne_random_state
 use sklearn_common,only:dp,require
 use sklearn_tsne,only:tsne
 use sklearn_tsne_bh,only:tsne_bh_objective
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(tsne)::model
 type(legacy_random_state)::rng,control
 type(csr_matrix)::sparse,zero_graph
 real(dp)::x(18,3),initial(18,2),v,error,collapsed(3,2)
 real(dp),allocatable::z(:,:),expected(:,:),gradient(:,:)
 integer::i
 do i=1,18;x(i,:)=[sin(.31_dp*i),cos(.17_dp*i),real(i,dp)/10];end do
 initial=.01_dp
 model%init='random';model%perplexity=2.5_dp;model%max_iter=300
 model%early_exaggeration=1;model%learning_rate=.1_dp;model%min_grad_norm=1
 model%random_state=42
 expected=model%fit_transform(x)
 call rng%seed(42);z=model%fit_transform(x,random_state=rng)
 call require(maxval(abs(z-expected))<1.e-12_dp,'borrowed random initialization matches first integer-seeded fit')
 control=rng;sparse=csr_from_dense(x)
 call model%fit(sparse,init=initial,random_state=rng)
 call require(rng%raw_uint32()==control%raw_uint32(),'explicit t-SNE initialization consumes no randomness')
 call rng%seed(42);call control%seed(42)
 model%init='pca';call model%fit(x,random_state=rng)
 call require(rng%raw_uint32()/=control%raw_uint32(),'PCA initialization advances borrowed stream')
 zero_graph%n_rows=3;zero_graph%n_cols=3
 zero_graph%indptr=[1,3,5,7];zero_graph%indices=[2,3,1,3,1,2];zero_graph%data=[0._dp,0._dp,0._dp,0._dp,0._dp,0._dp]
 collapsed=.01_dp
 call tsne_bh_objective(collapsed,zero_graph,1,.5_dp,error,gradient)
 call require(ieee_is_nan(error).and.all(gradient==0),'Source collapsed zero-probability cost and gradient')
 print *,'t-SNE borrowed random/PCA and explicit initialization PASS'
end program
