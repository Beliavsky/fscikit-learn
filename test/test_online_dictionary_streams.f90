program test_online_dictionary_streams
  use sklearn_common,only:dp,require
  use sklearn_dictionary,only:mini_batch_dictionary_learning,mini_batch_sparse_pca,dict_learning_online,online_dictionary_result
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(mini_batch_dictionary_learning)::a,b
  type(mini_batch_sparse_pca)::pca
  type(online_dictionary_result)::f
  type(legacy_random_state),target::r,s,other
  real(dp)::x(7,3),left,right
  real(dp),allocatable::z(:,:)
  character(30)::mode
  call get_command_argument(1,mode)
  x=0;a%n_components=4;a%max_iter=2;a%batch_size=3;a%max_no_improvement=-1;a%tol=0
  a%fit_algorithm='cd';a%random_state=-1;b=a
  call r%seed(42);s=r;call other%seed(123)
  if(mode=='negative_seed')then
    call a%fit(x)
    error stop 'negative seed accepted'
  end if
  call a%partial_fit(x,random_state=r);call b%partial_fit(x,random_state=s)
  call a%partial_fit(x);call b%partial_fit(x,random_state=other)
  call require(maxval(abs(a%components_-b%components_))==0,'partial fits retain their first stream')
  left=r%normal();right=s%normal();call require(left==right,'cached stream tail')
  call a%fit(x,random_state=r)
  f=dict_learning_online(x,4,alpha=1._dp,max_iter=2,batch_size=3,method='cd',random_state=s,tol=0._dp,max_no_improvement=-1)
  call require(maxval(abs(a%components_-f%dictionary))==0,'functional online stream adapter')
  pca%max_iter=1;pca%n_components=2;pca%method='cd';pca%random_state=-1
  call pca%fit(x,random_state=r);s=r;z=pca%transform(x)
  left=r%normal();right=s%normal();call require(left==right,'MiniBatchSparsePCA inference consumes no randomness')
  print *,'Online dictionary cached streams and SparsePCA: PASS'
end program
