program test_toy_datasets
  use sklearn_toy_datasets
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:kneighbors_classifier
  implicit none
  real(dp),allocatable::x(:,:),y(:),joint(:,:),images(:,:,:)
  integer,allocatable::labels(:),names(:)
  character(:),allocatable::features(:),targets(:),description
  type(kneighbors_classifier)::model
  integer::i,j
  call load_iris(x,labels,features,targets,description)
  call require(all(shape(x)==[150,4]).and.size(labels)==150,'iris shapes')
  call require(features(1)=='sepal length (cm)'.and.targets(3)=='virginica','iris metadata')
  model%n_neighbors=1;call model%fit(x,labels)
  call require(model%score(x,labels)==1._dp,'bundled data integrates with classifier')
  x=-999;labels=-999;features='changed';description='changed'
  call load_iris(x,labels,features,targets,description)
  call require(x(1,1)==5.1_dp.and.labels(1)==0,'each loader returns fresh owned arrays')
  call require(features(1)=='sepal length (cm)'.and.len(description)>1000,'metadata is freshly allocated')
  call load_wine(x,labels);call require(all(shape(x)==[178,13]),'wine shapes')
  call load_breast_cancer(x,labels);call require(all(shape(x)==[569,30]),'breast cancer shapes')
  call load_diabetes(x,y)
  call require(all(shape(x)==[442,10]).and.size(y)==442,'diabetes shapes')
  call require(maxval(abs(sum(x,dim=1)))<1.e-12_dp,'diabetes centered columns')
  call require(maxval(abs(sum(x*x,dim=1)-1))<1.e-12_dp,'diabetes unit column squared norms')
  call load_diabetes(x,y,scaled=.false.)
  call require(x(1,1)==59.and.y(1)==151,'diabetes raw features and targets')
  call load_linnerud(x,joint,features,targets)
  call require(all(shape(joint)==[20,3]).and.targets(1)=='Weight','multioutput linnerud target')
  call load_digits(x,labels,n_class=3,images=images,target_names=names)
  call require(size(x,2)==64.and.all(labels>=0).and.all(labels<3),'digits class filtering')
  call require(size(names)==10.and.names(10)==9,'digits target names retain all ten classes')
  do i=1,8
    do j=1,8
      call require(all(images(:,i,j)==x(:,(i-1)*8+j)),'digits image axis order')
    end do
  end do
  print *, 'Bundled dataset arrays, metadata, scaling, images and ownership: PASS'
end program
